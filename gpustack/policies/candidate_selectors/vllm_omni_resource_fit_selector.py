import logging
from typing import Any, Dict, List, Optional, Tuple

from gpustack.config import Config
from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    EVENT_ACTION_AUTO_SINGLE_GPU,
    EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
    EVENT_ACTION_DEFAULT,
    EVENT_ACTION_MANUAL_MULTI,
)
from gpustack.policies.candidate_selectors.custom_backend_resource_fit_selector import (
    CustomBackendResourceFitSelector,
)
from gpustack.policies.event_recorder.recorder import (
    EventLevelEnum,
    log_selector_info,
)
from gpustack.policies.omni_profiles import (
    OmniProfileEntry,
    ResolvedOmniMemoryPlan,
    declared_omni_arguments,
    has_unmodeled_omni_config,
    match_omni_profile,
    omni_placement_model,
    parse_explicit_omni_parallelism,
    resolve_omni_memory_plan,
    resolve_omni_platform,
    resolve_worker_omni_platform,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.utils import (
    ListMessageBuilder,
    estimate_model_vram,
    get_ram_claim_from_model_env,
    group_workers_by_gpu_type,
    is_encoder_only_model,
    sort_selected_workers_by_gpu_type_and_resource,
)
from gpustack.scheduler.calculator import (
    get_diffusers_model_index_with_workers,
    get_pretrained_config_with_workers,
)
from gpustack.schemas.models import (
    ComputedResourceClaim,
    Model,
    ModelInstance,
    is_image_or_video_model,
)
from gpustack.schemas.workers import Worker
from gpustack.utils.inference_backend import ScopedBackendFamilies
from gpustack.utils.unit import byte_to_gib

logger = logging.getLogger(__name__)


class VLLMOmniResourceFitSelector(CustomBackendResourceFitSelector):
    """Resource fit selector for vLLM-Omni deployments.

    Models vLLM-Omni's multi-stage memory allocation behavior across modalities
    (TTS, Omni-LLM, Hybrid AR+Diffusion, Pure Diffusion Image/Video, and Omni
    STT) using bundled upstream stage profiles, platform overrides
    (CUDA/NPU/ROCm/MUSA/XPU), and common CLI overrides (``--deploy-config``,
    ``--stage-overrides``, ``--gpu-memory-utilization``, ``--stage-id``).

    Key scheduling invariants:
    - Auto single-GPU, auto/label multi-GPU, and manual GPU selection all share
      ``_slot_specs_for_count`` and exact ``O(M * K)`` DP slot matching so per-
      GPU VRAM claims are consistent across every selection path.
    - Logical slots ``0..K-1`` are assigned strictly in ascending physical GPU
      index order to match ``sorted(gpu_indexes)`` exposed to the worker via
      ``CUDA_VISIBLE_DEVICES``.
    - Standard vLLM parallelism flags (``--tp``/``--pp``/``--dp``/``--pcp``)
      apply to open-topology models with TP/PP sharding weights and DP/PCP
      replicating full weights per replica.
    - Unmodeled advanced omni/diffusion parallelism flags and custom unbundled
      deploy configs keep existing auto-scheduling compatibility and surface an
      approximate-estimation notice rather than blocking deployment.
    """

    def __init__(
        self,
        cfg: Config,
        model: Model,
        model_instances: List[ModelInstance],
        *,
        backend_family: Optional[str] = None,
        families_by_owner: Optional[ScopedBackendFamilies] = None,
        resource_view: ResourceView,
    ):
        super().__init__(
            cfg,
            model,
            model_instances,
            backend_family=backend_family,
            families_by_owner=families_by_owner,
            resource_view=resource_view,
        )
        # Reject invalid explicit sizes at construction. Backend defaults
        # are available only during asynchronous candidate selection.
        self._set_omni_arguments(model)
        self._omni_profile: Optional[OmniProfileEntry] = None
        self._model_index: Optional[Dict[str, Any]] = None
        self._plans_by_platform: Dict[str, ResolvedOmniMemoryPlan] = {}
        self._default_plan: Optional[ResolvedOmniMemoryPlan] = None

    def _set_omni_arguments(self, model: Model) -> None:
        self._omni_args = declared_omni_arguments(model)
        (
            world_size,
            model_shards,
            weight_replicas,
        ) = parse_explicit_omni_parallelism(self._omni_args)
        # Flat world_size applies to unmatched open-topology deployments only;
        # explicit DP/PCP weight replication still prevents dividing full-copy
        # weights across replicas even when stage devices are explicitly pinned.
        self._explicit_world_size: Optional[int] = world_size
        self._explicit_model_shards: Optional[int] = model_shards
        self._explicit_weight_replicas: int = weight_replicas
        self._has_unmodeled_config = has_unmodeled_omni_config(self._omni_args)

    async def _load_omni_metadata(self, workers: List[Worker]) -> None:
        self._pretrained_config = None
        self._model_index = None
        try:
            self._pretrained_config = await get_pretrained_config_with_workers(
                self._model, workers, backend_family=self._backend_family
            )
        except Exception as e:
            logger.debug(
                "Could not load pretrained config for omni model %s: %s",
                self._model.name,
                e,
            )

        if is_image_or_video_model(self._model):
            try:
                self._model_index = await get_diffusers_model_index_with_workers(
                    self._model,
                    workers,
                    backend_family=self._backend_family,
                )
            except Exception as e:
                logger.debug(
                    "Could not load model_index.json for omni model %s: %s",
                    self._model.name,
                    e,
                )

        self._omni_profile = match_omni_profile(
            self._model,
            pretrained_config=self._pretrained_config,
            model_index=self._model_index,
            declared_arguments=self._omni_args,
        )
        self._plans_by_platform.clear()

        default_platform = "cuda"
        for worker in workers:
            if worker.status and worker.status.gpu_devices:
                default_platform = resolve_omni_platform(worker.status.gpu_devices[0])
                break
        self._default_plan = self._plan_for_platform(default_platform)

    def _plan_for_platform(self, platform: str) -> ResolvedOmniMemoryPlan:
        key = platform.lower()
        cached = self._plans_by_platform.get(key)
        if cached is not None:
            return cached
        plan = resolve_omni_memory_plan(
            self._model,
            self._omni_profile,
            platform=key,
            declared_arguments=self._omni_args,
            pretrained_config=self._pretrained_config,
        )
        self._plans_by_platform[key] = plan
        return plan

    @staticmethod
    def _claim_for_fraction(gpu_device: Any, fraction: float, weight_share: int) -> int:
        if fraction <= 0:
            return weight_share
        total = getattr(getattr(gpu_device, "memory", None), "total", None) or 0
        return max(weight_share, int(total * fraction))

    @staticmethod
    def _slot_budget(gpu_device: Any, fraction: float, active: bool) -> int:
        if not active or fraction <= 0:
            return 0
        total = getattr(getattr(gpu_device, "memory", None), "total", None) or 0
        return int(total * fraction)

    def _enforces_stage_budget(self, plan: ResolvedOmniMemoryPlan) -> bool:
        """Whether stage utilization fractions cap the engine's usable VRAM."""
        return plan.is_fraction_capped and not self._has_unmodeled_config

    def _required_budget_vram(self) -> int:
        return self._vram_claim * self._explicit_weight_replicas

    @staticmethod
    def _min_slot_budget(
        plan: ResolvedOmniMemoryPlan,
        weight_share: int,
        enforces_budget: bool,
    ) -> int:
        """Per-rank budget floor for symmetric open-topology or single-stage plans."""
        if enforces_budget and (
            not plan.has_explicit_topology or plan.stage_count == 1
        ):
            return weight_share
        return 0

    @staticmethod
    def _uses_exact_stage_fraction(
        plan: ResolvedOmniMemoryPlan,
        slot_count: int,
        enforces_budget: bool,
    ) -> bool:
        """Use exact stage fractions for multi-stage multi-GPU modeled layouts."""
        return (
            enforces_budget
            and plan.has_explicit_topology
            and plan.stage_count > 1
            and plan.active_slot_count > 1
            and slot_count >= plan.required_gpus
        )

    @staticmethod
    def _shortfall_rank(
        shortfall: Tuple[int, int, int, int, ResolvedOmniMemoryPlan, bool],
    ) -> Tuple[int, int]:
        """Smaller deficit (required - budget) is closer to fitting; break ties by budget."""
        budget, _, _, required, _, _ = shortfall
        return (max(0, required - budget), -budget)

    @classmethod
    def _stage_budget_total(
        cls,
        chosen_devices: List[Any],
        slot_fractions: Tuple[float, ...],
        active_flags: Tuple[bool, ...],
    ) -> int:
        return sum(
            cls._slot_budget(dev, frac, active)
            for dev, frac, active in zip(chosen_devices, slot_fractions, active_flags)
        )

    @classmethod
    def _max_physical_stage_budget(
        cls,
        ordered_devices: List[Any],
        slot_fractions: Tuple[float, ...],
        active_flags: Tuple[bool, ...],
        *,
        min_slot_budget: int = 0,
    ) -> Optional[Tuple[int, int]]:
        """Exact O(M * K) DP maximizing physical stage budget from memory.total."""
        m = len(ordered_devices)
        k = len(slot_fractions)
        if k == 0 or m < k:
            return None

        dp_prev: List[Optional[Tuple[int, int]]] = [None] * m
        for j in range(k):
            frac = slot_fractions[j]
            active = active_flags[j]
            dp_cur: List[Optional[Tuple[int, int]]] = [None] * m
            best_prev: Optional[Tuple[int, int]] = None
            for i in range(j, m - (k - 1 - j)):
                if j > 0:
                    prev_entry = dp_prev[i - 1]
                    if prev_entry is not None and (
                        best_prev is None or prev_entry > best_prev
                    ):
                        best_prev = prev_entry
                    if best_prev is None:
                        continue
                dev = ordered_devices[i]
                budget = cls._slot_budget(dev, frac, active)
                if min_slot_budget > 0 and active and budget < min_slot_budget:
                    continue
                card_total = getattr(getattr(dev, "memory", None), "total", None) or 0
                if j == 0:
                    dp_cur[i] = (budget, card_total)
                else:
                    assert best_prev is not None
                    dp_cur[i] = (best_prev[0] + budget, best_prev[1] + card_total)
            dp_prev = dp_cur

        best_final: Optional[Tuple[int, int]] = None
        for entry in dp_prev:
            if entry is not None and (best_final is None or entry > best_final):
                best_final = entry
        return best_final

    def _parallelism_conflict_message(
        self, plan: ResolvedOmniMemoryPlan
    ) -> Optional[str]:
        """Detect conflict between explicit gpus_per_replica and flat parallelism flags."""
        if (
            plan.has_explicit_topology
            or self._explicit_world_size is None
            or self._has_unmodeled_config
        ):
            return None
        explicit_gpr = (
            self._model.gpu_selector.gpus_per_replica
            if self._model.gpu_selector
            else None
        )
        if explicit_gpr and explicit_gpr != self._explicit_world_size:
            return (
                f"Configured gpus_per_replica ({explicit_gpr}) conflicts with "
                f"parallelism world size ({self._explicit_world_size}) from "
                f"backend parameters."
            )
        return None

    def _effective_target_gpu_count(
        self, plan: ResolvedOmniMemoryPlan
    ) -> Optional[int]:
        """Target GPU count for non-manual scheduling paths."""
        if not self._selected_gpu_workers:
            if self._gpu_count:
                return self._gpu_count
            explicit_gpr = (
                self._model.gpu_selector.gpus_per_replica
                if self._model.gpu_selector
                else None
            )
            if explicit_gpr:
                return explicit_gpr
        if (
            not plan.has_explicit_topology
            and not self._has_unmodeled_config
            and self._explicit_world_size is not None
        ):
            return self._explicit_world_size
        return None

    def _slot_specs_for_count(
        self, plan: ResolvedOmniMemoryPlan, slot_count: int
    ) -> Tuple[Tuple[float, ...], Tuple[bool, ...], int]:
        """Build per-slot fractions, active-stage mask, and per-active-slot weight share.

        Unified across auto single-GPU, auto/label multi-GPU, and manual GPU
        selection:
        - Explicit stage topologies (matched profile, ``--deploy-config``, or
          device-bearing ``--stage-overrides``) keep their exact per-slot
          fractions and active mask; extra/unused slots receive ``0.0`` and no
          weight share.
        - Unmatched single-stage models (generic diffusion or unknown omni
          models with ``--tensor-parallel-size`` / ``--data-parallel-size`` /
          ``gpus_per_replica``) replicate the per-rank fraction uniformly, and
          divide weights only across model-parallel shards (``active // dp``)
          because each DP replica loads a full weight copy.
        """
        if plan.has_explicit_topology:
            if slot_count < len(plan.slot_fractions):
                # Manual overcommit fallback with fewer GPUs than the stage
                # topology requires: keep the largest active slot fractions so
                # asymmetric profiles (e.g. [0.7, 0.9]) reserve conservatively
                # and stay consistent with reported vram_utilization.
                active_fracs = [
                    frac
                    for frac, active in zip(plan.slot_fractions, plan.active_slot_flags)
                    if active
                ]
                chosen_fracs = sorted(active_fracs, reverse=True)[:slot_count]
                pad = slot_count - len(chosen_fracs)
                slot_fractions = tuple(chosen_fracs) + (0.0,) * pad
                active_flags = (True,) * len(chosen_fracs) + (False,) * pad
            else:
                extra = slot_count - len(plan.slot_fractions)
                slot_fractions = plan.slot_fractions + (0.0,) * extra
                active_flags = plan.active_slot_flags + (False,) * extra
            active_count = max(1, sum(1 for active in active_flags if active))
        else:
            base_frac = plan.slot_fractions[0] if plan.slot_fractions else 0.0
            slot_fractions = (base_frac,) * slot_count
            active_flags = (True,) * slot_count
            active_count = max(1, slot_count)
        shard_count = max(1, active_count // self._explicit_weight_replicas)
        if (
            not plan.has_explicit_topology
            and not self._has_unmodeled_config
            and self._explicit_model_shards is not None
        ):
            # Do not divide weights beyond the explicitly declared TP*PP shards
            # (e.g. manual gpus_per_replica=2 with --tensor-parallel-size=1).
            shard_count = min(shard_count, self._explicit_model_shards)
        weight_share = self._vram_claim // shard_count
        return slot_fractions, active_flags, weight_share

    def _slot_claim(
        self,
        gpu_device: Any,
        fraction: float,
        active: bool,
        weight_share: int,
        *,
        use_fraction_exact: bool = False,
    ) -> int:
        if not active:
            return 0
        if use_fraction_exact and fraction > 0:
            return self._slot_budget(gpu_device, fraction, active)
        return self._claim_for_fraction(gpu_device, fraction, weight_share)

    def _run_feasible_slot_dp(
        self,
        ordered_devices: List[Any],
        slot_fractions: Tuple[float, ...],
        active_flags: Tuple[bool, ...],
        weight_share: int,
        allocatable: Any,
        *,
        maximize_budget: bool = False,
        use_fraction_exact: bool = False,
        min_slot_budget: int = 0,
    ) -> Optional[Tuple[List[Any], Dict[int, int]]]:
        """Exact O(M * K) DP selecting K devices in ascending index order.

        Maximizes either total remaining VRAM headroom or ``(total_budget,
        total_headroom)`` subject to every logical slot fitting on its GPU.
        """
        m = len(ordered_devices)
        k = len(slot_fractions)
        if k == 0 or m < k:
            return None

        dp_prev: List[Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = [None] * m
        for j in range(k):
            frac = slot_fractions[j]
            active = active_flags[j]
            dp_cur: List[Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = [None] * m
            best_prev: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None
            for i in range(j, m - (k - 1 - j)):
                if j > 0:
                    prev_entry = dp_prev[i - 1]
                    if prev_entry is not None and (
                        best_prev is None or prev_entry[0] > best_prev[0]
                    ):
                        best_prev = prev_entry
                    if best_prev is None:
                        continue
                dev = ordered_devices[i]
                slot_budget = self._slot_budget(dev, frac, active)
                if min_slot_budget > 0 and active and slot_budget < min_slot_budget:
                    continue
                claim = self._slot_claim(
                    dev,
                    frac,
                    active,
                    weight_share,
                    use_fraction_exact=use_fraction_exact,
                )
                avail = allocatable.vram.get(dev.index, 0)
                if avail < claim:
                    continue
                headroom = avail - claim
                step_score = (slot_budget, headroom) if maximize_budget else (headroom,)
                if j == 0:
                    dp_cur[i] = (step_score, (i,))
                else:
                    assert best_prev is not None
                    combined = tuple(a + b for a, b in zip(best_prev[0], step_score))
                    dp_cur[i] = (combined, best_prev[1] + (i,))
            dp_prev = dp_cur

        best_final: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None
        for entry in dp_prev:
            if entry is not None and (best_final is None or entry[0] > best_final[0]):
                best_final = entry
        if best_final is None:
            return None

        chosen_devices = [ordered_devices[i] for i in best_final[1]]
        vram_distribution = {
            dev.index: self._slot_claim(
                dev,
                frac,
                active,
                weight_share,
                use_fraction_exact=use_fraction_exact,
            )
            for dev, frac, active in zip(chosen_devices, slot_fractions, active_flags)
        }
        return chosen_devices, vram_distribution

    def _select_best_feasible_slots(
        self,
        ordered_devices: List[Any],
        slot_fractions: Tuple[float, ...],
        active_flags: Tuple[bool, ...],
        weight_share: int,
        allocatable: Any,
        *,
        min_total_budget: int = 0,
        use_fraction_exact: bool = False,
        min_slot_budget: int = 0,
    ) -> Optional[Tuple[List[Any], Dict[int, int]]]:
        """Select K feasible devices, enforcing aggregate and per-rank budgets."""
        result = self._run_feasible_slot_dp(
            ordered_devices,
            slot_fractions,
            active_flags,
            weight_share,
            allocatable,
            maximize_budget=False,
            use_fraction_exact=use_fraction_exact,
            min_slot_budget=min_slot_budget,
        )
        if result is None or min_total_budget <= 0:
            return result
        chosen_devices, _ = result
        if (
            self._stage_budget_total(chosen_devices, slot_fractions, active_flags)
            >= min_total_budget
        ):
            return result

        distinct_totals = {
            getattr(getattr(dev, "memory", None), "total", None) or 0
            for dev in ordered_devices
        }
        if len(distinct_totals) <= 1:
            return None
        budget_result = self._run_feasible_slot_dp(
            ordered_devices,
            slot_fractions,
            active_flags,
            weight_share,
            allocatable,
            maximize_budget=True,
            use_fraction_exact=use_fraction_exact,
            min_slot_budget=min_slot_budget,
        )
        if budget_result is None:
            return None
        if (
            self._stage_budget_total(budget_result[0], slot_fractions, active_flags)
            < min_total_budget
        ):
            return None
        return budget_result

    def _select_best_overcommit_slots(
        self,
        ordered_devices: List[Any],
        slot_fractions: Tuple[float, ...],
        active_flags: Tuple[bool, ...],
        weight_share: int,
        allocatable: Any,
        *,
        use_fraction_exact: bool = False,
    ) -> Optional[Tuple[List[Any], Dict[int, int], int]]:
        """Exact O(M * K) DP selecting K devices minimizing total VRAM deficit."""
        m = len(ordered_devices)
        k = len(slot_fractions)
        if k == 0 or m < k:
            return None

        # State key minimized: (total_deficit, -total_headroom)
        dp_prev: List[Optional[Tuple[int, int, Tuple[int, ...]]]] = [None] * m
        for j in range(k):
            frac = slot_fractions[j]
            active = active_flags[j]
            dp_cur: List[Optional[Tuple[int, int, Tuple[int, ...]]]] = [None] * m
            best_prev: Optional[Tuple[int, int, Tuple[int, ...]]] = None
            for i in range(j, m - (k - 1 - j)):
                if j > 0:
                    prev_entry = dp_prev[i - 1]
                    if prev_entry is not None and (
                        best_prev is None or prev_entry[:2] < best_prev[:2]
                    ):
                        best_prev = prev_entry
                    if best_prev is None:
                        continue
                dev = ordered_devices[i]
                claim = self._slot_claim(
                    dev,
                    frac,
                    active,
                    weight_share,
                    use_fraction_exact=use_fraction_exact,
                )
                avail = allocatable.vram.get(dev.index, 0)
                deficit = max(0, claim - avail)
                neg_headroom = -(avail - claim)
                if j == 0:
                    dp_cur[i] = (deficit, neg_headroom, (i,))
                else:
                    assert best_prev is not None
                    dp_cur[i] = (
                        best_prev[0] + deficit,
                        best_prev[1] + neg_headroom,
                        best_prev[2] + (i,),
                    )
            dp_prev = dp_cur

        best_final: Optional[Tuple[int, int, Tuple[int, ...]]] = None
        for entry in dp_prev:
            if entry is not None and (best_final is None or entry[:2] < best_final[:2]):
                best_final = entry
        if best_final is None:
            return None

        chosen_devices = [ordered_devices[i] for i in best_final[2]]
        vram_distribution = {
            dev.index: self._slot_claim(
                dev,
                frac,
                active,
                weight_share,
                use_fraction_exact=use_fraction_exact,
            )
            for dev, frac, active in zip(chosen_devices, slot_fractions, active_flags)
        }
        return chosen_devices, vram_distribution, best_final[0]

    def _build_default_message(self) -> ListMessageBuilder:
        default_msg_list = ListMessageBuilder(
            f"The model requires approximately {byte_to_gib(self._vram_claim)} GiB of VRAM"
            f" and {byte_to_gib(self._ram_claim)} GiB of RAM."
        )
        plan = self._default_plan
        if plan is None:
            return default_msg_list

        if plan.required_gpus > 1:
            pct_list = ", ".join(
                (
                    f"{int(round(f * 100))}%"
                    if f > 0
                    else ("weight-based" if active else "unused")
                )
                for f, active in zip(plan.slot_fractions, plan.active_slot_flags)
            )
            default_msg_list.append(
                f"vLLM-Omni stage configuration requires {plan.required_gpus} GPUs "
                f"with per-GPU VRAM utilization [{pct_list}]."
            )
        elif plan.uses_card_fraction:
            pct = int(round(plan.slot_fractions[0] * 100))
            if (
                self._enforces_stage_budget(plan)
                and not plan.has_overcommitted_slot
                and plan.slot_fractions[0] > 0
            ):
                min_total = int(self._required_budget_vram() / plan.slot_fractions[0])
                target_gpus = self._effective_target_gpu_count(plan)
                scope = (
                    " across all GPUs"
                    if target_gpus is not None and target_gpus > 1
                    else ""
                )
                default_msg_list.append(
                    f"vLLM-Omni requires at least {pct}% of each GPU's total VRAM to be allocatable "
                    f"(at least {byte_to_gib(min_total)} GiB of total VRAM{scope})."
                )
            else:
                default_msg_list.append(
                    f"vLLM-Omni requires at least {pct}% of each GPU's total VRAM to be allocatable."
                )
        if self._has_unmodeled_config:
            default_msg_list.append(
                "Advanced vLLM-Omni parallelism or custom deploy config detected; "
                "resource estimation is approximate and can be adjusted via "
                "gpus_per_replica or GPUSTACK_MODEL_VRAM_CLAIM."
            )
        return default_msg_list

    async def select_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        # Backend environment values render the command, but must not
        # become model-level resource overrides such as GPUSTACK_MODEL_VRAM_CLAIM.
        self._set_omni_arguments(await omni_placement_model(self._model))
        await self._load_omni_metadata(workers)

        estimate_kwargs = (
            {"pretrained_config": self._pretrained_config}
            if is_encoder_only_model(self._model)
            and self._pretrained_config is not None
            else {}
        )
        self._vram_claim = await estimate_model_vram(
            self._model, self._config.huggingface_token, workers, **estimate_kwargs
        )
        self._ram_claim = max(int(self._vram_claim * 0.1), 2 * 1024**3)
        declared_ram = get_ram_claim_from_model_env(self._model)
        if declared_ram is not None:
            self._ram_claim = declared_ram

        log_selector_info(
            logger,
            "Calculated vLLM-Omni resource claim for model %s, "
            "VRAM weight claim: %s, RAM claim: %s, profile: %s, default plan: %s",
            self._model.readable_source,
            self._vram_claim,
            self._ram_claim,
            self._omni_profile.model_type if self._omni_profile else None,
            self._default_plan,
        )

        self._event_collector.add(
            EventLevelEnum.INFO,
            EVENT_ACTION_DEFAULT,
            str(self._build_default_message()),
        )

        explicit_single_gpu = (
            self._model.gpu_selector is not None
            and self._model.gpu_selector.gpus_per_replica == 1
        )
        if self._has_unmodeled_config and not explicit_single_gpu:
            # Prefer multi-GPU workers first when advanced parallelism or custom
            # deploy configs may span multiple cards, falling back to single-GPU
            # workers when only 1-GPU hosts are available.
            candidate_functions = [
                self.find_manual_gpu_selection_candidates,
                self.find_single_worker_multi_gpu_candidates,
                self.find_single_worker_single_gpu_candidates,
            ]
        else:
            candidate_functions = [
                self.find_manual_gpu_selection_candidates,
                self.find_single_worker_single_gpu_candidates,
                self.find_single_worker_multi_gpu_candidates,
            ]
        if self._model.cpu_offloading and not (
            self._model.gpu_selector and self._model.gpu_selector.label_selector
        ):
            candidate_functions.append(self._find_cpu_only_candidates)

        for candidate_func in candidate_functions:
            if self.should_skip_candidate_func(candidate_func):
                continue

            logger.debug(
                "vLLM-Omni selector for model %s, trying: %s",
                self._model.readable_source,
                candidate_func.__name__,
            )

            candidates = candidate_func(workers)
            if candidates:
                for candidate in candidates:
                    candidate.estimated_vram_claim = self._vram_claim
                    candidate.pretrained_config = self._pretrained_config
                self._set_messages()
                return candidates

        self._add_no_candidates_message()
        self._set_messages()
        return []

    def _make_candidate(
        self,
        worker: Worker,
        gpu_type: Optional[str],
        chosen_devices: List[Any],
        vram_claims: Dict[int, int],
        plan: ResolvedOmniMemoryPlan,
        *,
        overcommit: bool = False,
    ) -> ModelInstanceScheduleCandidate:
        self._reserved_vram = max(self._reserved_vram, sum(vram_claims.values()))
        return ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_type=gpu_type,
            gpu_indexes=[dev.index for dev in chosen_devices],
            computed_resource_claim=ComputedResourceClaim(
                ram=self._ram_claim,
                vram=vram_claims,
                vram_utilization=plan.max_fraction if plan.uses_card_fraction else None,
            ),
            overcommit=overcommit,
        )

    def _manual_warnings(
        self,
        worker_name: str,
        selected_count: int,
        requested_slot_count: int,
        plan: ResolvedOmniMemoryPlan,
    ) -> List[str]:
        """Collect non-blocking warnings for manual GPU selection overcommit."""
        warnings: List[str] = []
        conflict = self._parallelism_conflict_message(plan)
        if conflict is not None:
            warnings.append(conflict)
        actual_slot_count = min(requested_slot_count, selected_count)
        if (
            plan.has_explicit_topology
            and not self._has_unmodeled_config
            and self._explicit_world_size is not None
            and self._explicit_world_size > actual_slot_count
        ):
            warnings.append(
                f"Parallelism world size ({self._explicit_world_size}) from backend "
                f"parameters exceeds the {actual_slot_count} GPU(s) selected on "
                f"worker {worker_name}."
            )
        if selected_count < requested_slot_count:
            warnings.append(
                f"Selected {selected_count} GPU(s) on worker {worker_name}, "
                f"but deployment requires at least {requested_slot_count} GPU(s)."
            )
        elif selected_count < plan.required_gpus:
            warnings.append(
                f"Selected {selected_count} GPU(s) on worker {worker_name}, "
                f"but vLLM-Omni stage configuration requires at least "
                f"{plan.required_gpus} GPU(s)."
            )
        elif requested_slot_count < plan.required_gpus:
            warnings.append(
                f"Configured gpus_per_replica ({requested_slot_count}) on worker "
                f"{worker_name} is fewer than the {plan.required_gpus} GPU(s) "
                f"required by vLLM-Omni stage configuration."
            )
        if plan.has_overcommitted_slot:
            warnings.append(
                f"vLLM-Omni stage configuration on worker {worker_name} exceeds 100% "
                f"VRAM utilization on a single GPU ({plan.slot_fractions})."
            )
        return warnings

    def _manual_multi_gpu_budget_warning(
        self,
        worker_name: str,
        chosen: List[Any],
        slot_fractions: Tuple[float, ...],
        active_flags: Tuple[bool, ...],
        plan: ResolvedOmniMemoryPlan,
        required_budget: int,
        min_slot_budget: int,
    ) -> Optional[str]:
        budget = self._stage_budget_total(chosen, slot_fractions, active_flags)
        if budget < required_budget:
            return self._manual_budget_shortfall_message(
                worker_name,
                [dev.index for dev in chosen],
                plan,
                budget,
                required_budget,
            )
        if min_slot_budget <= 0:
            return None
        under_rank = [
            (dev.index, self._slot_budget(dev, frac, active))
            for dev, frac, active in zip(chosen, slot_fractions, active_flags)
            if active and self._slot_budget(dev, frac, active) < min_slot_budget
        ]
        if not under_rank:
            return None
        low_idx, low_budget = min(under_rank, key=lambda x: x[1])
        return self._manual_budget_shortfall_message(
            worker_name,
            [low_idx],
            plan,
            low_budget,
            min_slot_budget,
        )

    def _evaluate_manual_worker(
        self,
        worker: Worker,
        gpu_type: Optional[str],
        non_overcommit: List[ModelInstanceScheduleCandidate],
        overcommit: List[Tuple[int, bool, ModelInstanceScheduleCandidate, List[str]]],
    ) -> Optional[str]:
        platform = resolve_worker_omni_platform(worker, gpu_type)
        plan = self._plan_for_platform(platform)

        selected_devices = sorted(
            worker.status.gpu_devices or [], key=lambda d: d.index
        )
        if not selected_devices:
            return f"No selected GPUs available on worker {worker.name}."

        explicit_gpr = (
            self._model.gpu_selector.gpus_per_replica
            if self._model.gpu_selector
            else None
        )
        if explicit_gpr:
            requested_slot_count = explicit_gpr
        elif (
            not plan.has_explicit_topology
            and not self._has_unmodeled_config
            and self._explicit_world_size is not None
        ):
            requested_slot_count = self._explicit_world_size
        else:
            requested_slot_count = len(selected_devices)

        if requested_slot_count <= 0:
            return f"Invalid gpus_per_replica ({requested_slot_count}) on worker {worker.name}."

        warnings = self._manual_warnings(
            worker.name, len(selected_devices), requested_slot_count, plan
        )
        slot_count = min(requested_slot_count, len(selected_devices))

        allocatable = self._resource_view.allocatable(worker, gpu_type)
        ram_ok = allocatable.ram >= self._ram_claim
        slot_fractions, active_flags, weight_share = self._slot_specs_for_count(
            plan, slot_count
        )

        enforces_budget = self._enforces_stage_budget(plan)
        required_budget = self._required_budget_vram() if enforces_budget else 0

        if slot_count == 1:
            for dev in selected_devices:
                claim = self._slot_claim(
                    dev, slot_fractions[0], active_flags[0], weight_share
                )
                avail = allocatable.vram.get(dev.index, 0)
                deficit = max(0, claim - avail)
                cand_warnings = list(warnings)
                budget_shortfall = False
                if enforces_budget:
                    budget = self._slot_budget(dev, slot_fractions[0], active_flags[0])
                    if budget < required_budget:
                        budget_shortfall = True
                        cand_warnings.append(
                            self._manual_budget_shortfall_message(
                                worker.name,
                                [dev.index],
                                plan,
                                budget,
                                required_budget,
                            )
                        )
                fits = (
                    deficit == 0
                    and ram_ok
                    and not budget_shortfall
                    and not cand_warnings
                )
                cand = self._make_candidate(
                    worker,
                    gpu_type,
                    [dev],
                    {dev.index: claim},
                    plan,
                    overcommit=not fits,
                )
                if fits:
                    non_overcommit.append(cand)
                else:
                    overcommit.append(
                        (deficit, deficit > 0 or not ram_ok, cand, cand_warnings)
                    )
            return None

        use_exact = self._uses_exact_stage_fraction(plan, slot_count, enforces_budget)
        min_slot_budget = self._min_slot_budget(plan, weight_share, enforces_budget)

        if ram_ok and not warnings:
            feasible = self._select_best_feasible_slots(
                selected_devices,
                slot_fractions,
                active_flags,
                weight_share,
                allocatable,
                min_total_budget=required_budget,
                use_fraction_exact=use_exact,
                min_slot_budget=min_slot_budget,
            )
            if feasible is not None:
                chosen, vram_claims = feasible
                non_overcommit.append(
                    self._make_candidate(
                        worker, gpu_type, chosen, vram_claims, plan, overcommit=False
                    )
                )
                return None

        fallback = self._select_best_overcommit_slots(
            selected_devices,
            slot_fractions,
            active_flags,
            weight_share,
            allocatable,
            use_fraction_exact=use_exact,
        )
        if fallback is not None:
            chosen, vram_claims, deficit = fallback
            cand_warnings = list(warnings)
            if enforces_budget:
                budget_warn = self._manual_multi_gpu_budget_warning(
                    worker.name,
                    chosen,
                    slot_fractions,
                    active_flags,
                    plan,
                    required_budget,
                    min_slot_budget,
                )
                if budget_warn:
                    cand_warnings.append(budget_warn)
            overcommit.append(
                (
                    deficit,
                    deficit > 0 or not ram_ok,
                    self._make_candidate(
                        worker, gpu_type, chosen, vram_claims, plan, overcommit=True
                    ),
                    cand_warnings,
                )
            )
        return None

    def find_manual_gpu_selection_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        if not self._selected_gpu_workers:
            return []

        if len(self._selected_gpu_workers) > 1:
            self._event_collector.add(
                EventLevelEnum.ERROR,
                EVENT_ACTION_MANUAL_MULTI,
                str(
                    ListMessageBuilder(
                        "Manual GPU selection across multiple workers is not "
                        "supported for vLLM-Omni."
                    )
                ),
            )
            return []

        if (
            self._model.gpu_selector
            and self._model.gpu_selector.gpu_ids
            and self._gpu_count == len(self._model.gpu_selector.gpu_ids)
            and len(self._selected_gpu_indexes_by_gpu_type_and_worker.keys()) > 1
        ):
            self._event_collector.add(
                EventLevelEnum.ERROR,
                EVENT_ACTION_MANUAL_MULTI,
                str(
                    ListMessageBuilder(
                        "Deployment with heterogeneous GPU types is not supported, "
                        "please select GPUs of the same type or update GPUs per replica."
                    )
                ),
            )
            return []

        selected_workers_by_gpu_type = sort_selected_workers_by_gpu_type_and_resource(
            workers,
            self._selected_gpu_indexes_by_gpu_type_and_worker,
            self.get_worker_allocatable_resource,
        )

        non_overcommit: List[ModelInstanceScheduleCandidate] = []
        overcommit: List[
            Tuple[int, bool, ModelInstanceScheduleCandidate, List[str]]
        ] = []
        topology_errors: List[str] = []

        for gpu_type, workers_of_type in selected_workers_by_gpu_type.items():
            for worker in workers_of_type:
                err = self._evaluate_manual_worker(
                    worker, gpu_type, non_overcommit, overcommit
                )
                if err:
                    topology_errors.append(err)

        if non_overcommit:
            return non_overcommit

        if topology_errors and not overcommit:
            self._event_collector.add(
                EventLevelEnum.ERROR,
                EVENT_ACTION_MANUAL_MULTI,
                str(ListMessageBuilder(topology_errors)),
            )
            return []

        if self._model.replicas > 1:
            self._event_collector.add(
                EventLevelEnum.INFO,
                EVENT_ACTION_MANUAL_MULTI,
                str(
                    ListMessageBuilder(
                        f"Found {len(overcommit)} candidate, manual scheduling for "
                        "multi-replica model instances does not allow overcommit or "
                        "heterogeneous deployment topologies."
                    )
                ),
            )
            return []

        if overcommit:
            overcommit.sort(key=lambda item: (bool(item[3]), item[0]))
            _, resource_shortfall, best, manual_warnings = overcommit[0]
            best.overcommit = True
            warning_msgs: List[str] = list(manual_warnings)
            if resource_shortfall or not warning_msgs:
                warning_msgs.append(
                    f"Selected GPUs {best.gpu_indexes} on worker {best.worker.name} "
                    "do not meet the full vLLM-Omni VRAM/RAM requirement."
                )
            self._event_collector.add(
                EventLevelEnum.INFO,
                EVENT_ACTION_MANUAL_MULTI,
                str(ListMessageBuilder(warning_msgs)),
            )
            return [best]

        return []

    @staticmethod
    def _stage_override_hint(plan: ResolvedOmniMemoryPlan) -> str:
        if plan.stage_count <= 1:
            return ""
        return (
            " Use --stage-overrides to adjust per-stage gpu_memory_utilization "
            "or assign stages to separate GPUs."
        )

    @classmethod
    def _overcommitted_slot_message(cls, plan: ResolvedOmniMemoryPlan) -> str:
        base = (
            f"vLLM-Omni stage configuration exceeds 100% VRAM utilization on a single "
            f"GPU ({int(round(plan.max_fraction * 100))}%)."
        )
        if plan.stage_count > 1:
            return (
                f"{base} Flat --gpu-memory-utilization applies to each stage;"
                " use --stage-overrides to adjust per-stage gpu_memory_utilization"
                " or assign stages to separate GPUs."
            )
        return base

    @classmethod
    def _manual_budget_shortfall_message(
        cls,
        worker_name: str,
        gpu_indexes: List[int],
        plan: ResolvedOmniMemoryPlan,
        budget_bytes: int,
        required_bytes: int,
    ) -> str:
        return (
            f"Selected GPUs {gpu_indexes} on worker {worker_name} provide "
            f"{byte_to_gib(budget_bytes)} GiB of VRAM under the configured "
            f"vLLM-Omni stage utilization, which is below the estimated "
            f"{byte_to_gib(required_bytes)} GiB requirement."
            f"{cls._stage_override_hint(plan)}"
        )

    @classmethod
    def _auto_budget_shortfall_message(
        cls,
        plan: ResolvedOmniMemoryPlan,
        gpu_count: int,
        budget_bytes: int,
        total_vram_bytes: int,
        required_bytes: int,
        *,
        per_rank: bool = False,
    ) -> str:
        if per_rank:
            active_frac = next(
                (
                    f
                    for f, a in zip(plan.slot_fractions, plan.active_slot_flags)
                    if a and f > 0
                ),
                plan.max_fraction,
            )
            pct = int(round(active_frac * 100))
            base = (
                f"A candidate GPU ({byte_to_gib(total_vram_bytes)} GiB) for the "
                f"{gpu_count}-GPU layout provides {byte_to_gib(budget_bytes)} GiB "
                f"of VRAM under the configured {pct}% vLLM-Omni stage utilization, "
                f"which is below the estimated {byte_to_gib(required_bytes)} GiB "
                f"per-GPU requirement."
            )
        elif gpu_count <= 1:
            pct = int(round(plan.slot_fractions[0] * 100))
            base = (
                f"The largest available GPU ({byte_to_gib(total_vram_bytes)} GiB) "
                f"provides {byte_to_gib(budget_bytes)} GiB of VRAM under the "
                f"configured {pct}% vLLM-Omni stage utilization, which is below the "
                f"estimated {byte_to_gib(required_bytes)} GiB requirement."
            )
        else:
            base = (
                f"The largest available worker ({byte_to_gib(total_vram_bytes)} GiB "
                f"across {gpu_count} GPUs) provides {byte_to_gib(budget_bytes)} GiB "
                f"of VRAM under the configured vLLM-Omni stage utilization, which is "
                f"below the estimated {byte_to_gib(required_bytes)} GiB requirement."
            )
        return f"{base}{cls._stage_override_hint(plan)}"

    def find_single_worker_single_gpu_candidates(  # noqa: C901
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        candidates: List[ModelInstanceScheduleCandidate] = []
        largest_vram = 0
        skipped_all_for_topology = True
        conflict_msg: Optional[str] = None
        overcommit_msg: Optional[str] = None
        best_budget_shortfall: Optional[
            Tuple[int, int, int, ResolvedOmniMemoryPlan]
        ] = None
        any_gpu_met_budget = False

        workers_by_gpu_type = group_workers_by_gpu_type(workers)
        for gpu_type, workers_of_type in workers_by_gpu_type.items():
            for worker in workers_of_type:
                if not worker.status or not worker.status.gpu_devices:
                    continue

                platform = resolve_worker_omni_platform(worker, gpu_type)
                plan = self._plan_for_platform(platform)
                conflict = self._parallelism_conflict_message(plan)
                if conflict is not None:
                    conflict_msg = conflict
                    continue
                target_gpu_count = self._effective_target_gpu_count(plan)
                min_flat_gpus = (
                    self._explicit_world_size
                    if not plan.has_explicit_topology
                    and self._explicit_world_size is not None
                    else 1
                )
                if (
                    plan.required_gpus > 1
                    or min_flat_gpus > 1
                    or (target_gpu_count is not None and target_gpu_count > 1)
                ):
                    continue
                if plan.has_overcommitted_slot:
                    overcommit_msg = self._overcommitted_slot_message(plan)
                    continue
                skipped_all_for_topology = False

                slot_fractions, active_flags, weight_share = self._slot_specs_for_count(
                    plan, 1
                )
                enforces_budget = self._enforces_stage_budget(plan)
                required_budget = self._required_budget_vram() if enforces_budget else 0
                allocatable = self._resource_view.allocatable(worker, gpu_type)

                for gpu_device in worker.status.gpu_devices:
                    if gpu_device.type != gpu_type:
                        continue
                    gpu_index = gpu_device.index
                    if gpu_index not in allocatable.vram:
                        continue
                    available_vram = allocatable.vram[gpu_index]
                    claim = self._slot_claim(
                        gpu_device, slot_fractions[0], active_flags[0], weight_share
                    )
                    self._reserved_vram = max(self._reserved_vram, claim)
                    budget_ok = True
                    if enforces_budget:
                        budget = self._slot_budget(
                            gpu_device, slot_fractions[0], active_flags[0]
                        )
                        if budget < required_budget:
                            budget_ok = False
                            card_total = (
                                getattr(getattr(gpu_device, "memory", None), "total", 0)
                                or 0
                            )
                            if (
                                best_budget_shortfall is None
                                or budget > best_budget_shortfall[0]
                            ):
                                best_budget_shortfall = (
                                    budget,
                                    card_total,
                                    required_budget,
                                    plan,
                                )
                    if budget_ok:
                        any_gpu_met_budget = True
                    if (
                        budget_ok
                        and available_vram >= claim
                        and allocatable.ram >= self._ram_claim
                    ):
                        candidates.append(
                            self._make_candidate(
                                worker,
                                gpu_type,
                                [gpu_device],
                                {gpu_index: claim},
                                plan,
                                overcommit=False,
                            )
                        )
                    largest_vram = max(largest_vram, available_vram)

        if not candidates:
            if not skipped_all_for_topology:
                if not any_gpu_met_budget and best_budget_shortfall is not None:
                    budget, card_total, required, shortfall_plan = best_budget_shortfall
                    event_msg = ListMessageBuilder(
                        self._auto_budget_shortfall_message(
                            shortfall_plan, 1, budget, card_total, required
                        )
                    )
                else:
                    event_msg = ListMessageBuilder(
                        f"The current available GPU only has "
                        f"{byte_to_gib(largest_vram)} GiB allocatable VRAM."
                    )
                self._event_collector.add(
                    EventLevelEnum.INFO,
                    EVENT_ACTION_AUTO_SINGLE_GPU,
                    str(event_msg),
                )
            elif overcommit_msg is not None:
                self._event_collector.add(
                    EventLevelEnum.ERROR,
                    EVENT_ACTION_AUTO_SINGLE_GPU,
                    str(ListMessageBuilder(overcommit_msg)),
                )
            elif conflict_msg is not None:
                self._event_collector.add(
                    EventLevelEnum.ERROR,
                    EVENT_ACTION_AUTO_SINGLE_GPU,
                    str(ListMessageBuilder(conflict_msg)),
                )
        return candidates

    def _candidate_slot_counts_for_multi_gpu(
        self,
        plan: ResolvedOmniMemoryPlan,
        available_gpu_count: int,
        target_gpu_count: Optional[int],
    ) -> List[int]:
        if target_gpu_count is not None:
            if target_gpu_count < max(2, plan.required_gpus):
                return []
            return [target_gpu_count] if target_gpu_count <= available_gpu_count else []
        if plan.required_gpus > 1:
            return (
                [plan.required_gpus]
                if plan.required_gpus <= available_gpu_count
                else []
            )
        if plan.has_explicit_topology:
            # A matched single-GPU stage profile (e.g. qwen3_tts on device "0")
            # cannot auto-spill across multiple GPUs.
            return []
        if available_gpu_count < 2:
            return []
        min_count = (
            max(2, self._explicit_world_size)
            if self._explicit_world_size is not None
            else 2
        )
        counts = list(range(min_count, available_gpu_count + 1))
        if self._has_unmodeled_config:
            # Prefer all available GPUs on the worker when full parallelism
            # cannot be inferred, avoiding under-allocation for e.g. TP + Ulysses.
            counts.reverse()
        return counts

    def _match_multi_gpu_on_worker(  # noqa: C901
        self,
        worker: Worker,
        gpu_type: str,
        plan: ResolvedOmniMemoryPlan,
        allocatable: Any,
        target_gpu_count: Optional[int],
    ) -> Tuple[
        Optional[ModelInstanceScheduleCandidate],
        int,
        int,
        Optional[Tuple[int, int, int, int, ResolvedOmniMemoryPlan, bool]],
        bool,
    ]:
        """Assign logical slots onto GPUs in ascending index order via exact DP.

        Shared by multi-GPU stage topologies, label-selected ``gpus_per_replica``,
        explicit ``--tensor-parallel-size``, and unmatched pure-diffusion
        weight-splitting so every scheduling path computes identical per-GPU
        claims.
        """
        typed_devices = sorted(
            [
                dev
                for dev in (worker.status.gpu_devices or [])
                if dev.type == gpu_type and dev.index in allocatable.vram
            ],
            key=lambda d: d.index,
        )
        total_available = sum(allocatable.vram[d.index] for d in typed_devices)

        if plan.has_overcommitted_slot:
            return None, total_available, len(typed_devices), None, False

        candidate_counts = self._candidate_slot_counts_for_multi_gpu(
            plan, len(typed_devices), target_gpu_count
        )
        if not candidate_counts:
            return None, total_available, len(typed_devices), None, False

        enforces_budget = self._enforces_stage_budget(plan)
        required_budget = self._required_budget_vram() if enforces_budget else 0
        met_physical_budget = not enforces_budget
        budget_shortfall: Optional[
            Tuple[int, int, int, int, ResolvedOmniMemoryPlan, bool]
        ] = None

        slot_specs: List[Tuple[int, Tuple[float, ...], Tuple[bool, ...], int]] = []
        for slot_count in candidate_counts:
            slot_fractions, active_flags, weight_share = self._slot_specs_for_count(
                plan, slot_count
            )
            slot_specs.append((slot_count, slot_fractions, active_flags, weight_share))
            if enforces_budget:
                min_slot_budget = self._min_slot_budget(
                    plan, weight_share, enforces_budget
                )
                phys = self._max_physical_stage_budget(
                    typed_devices,
                    slot_fractions,
                    active_flags,
                    min_slot_budget=min_slot_budget,
                )
                if phys is not None and phys[0] >= required_budget:
                    met_physical_budget = True
                elif not met_physical_budget:
                    if phys is not None:
                        budget, total_vram = phys
                        shortfall_required = required_budget
                        is_per_rank = False
                    else:
                        # Per-rank shortfall: pick the bottleneck GPU among the
                        # top active_count cards by total memory.
                        active_count = max(1, sum(1 for a in active_flags if a))
                        active_frac = next(
                            (
                                f
                                for f, a in zip(slot_fractions, active_flags)
                                if a and f > 0
                            ),
                            0.0,
                        )
                        by_size = sorted(
                            typed_devices,
                            key=lambda d: getattr(
                                getattr(d, "memory", None), "total", 0
                            )
                            or 0,
                            reverse=True,
                        )
                        bottleneck = by_size[active_count - 1]
                        budget = self._slot_budget(bottleneck, active_frac, True)
                        total_vram = (
                            getattr(getattr(bottleneck, "memory", None), "total", 0)
                            or 0
                        )
                        shortfall_required = min_slot_budget
                        is_per_rank = True
                    candidate_shortfall = (
                        budget,
                        total_vram,
                        slot_count,
                        shortfall_required,
                        plan,
                        is_per_rank,
                    )
                    if budget_shortfall is None or self._shortfall_rank(
                        candidate_shortfall
                    ) < self._shortfall_rank(budget_shortfall):
                        budget_shortfall = candidate_shortfall

        if met_physical_budget:
            budget_shortfall = None

        for slot_count, slot_fractions, active_flags, weight_share in slot_specs:
            use_exact = self._uses_exact_stage_fraction(
                plan, slot_count, enforces_budget
            )
            min_slot_budget = self._min_slot_budget(plan, weight_share, enforces_budget)
            sample_reserved = sum(
                self._slot_claim(
                    dev,
                    frac,
                    active,
                    weight_share,
                    use_fraction_exact=use_exact,
                )
                for dev, frac, active in zip(
                    typed_devices[:slot_count], slot_fractions, active_flags
                )
            )
            self._reserved_vram = max(self._reserved_vram, sample_reserved)

            if allocatable.ram < self._ram_claim:
                return (
                    None,
                    total_available,
                    len(typed_devices),
                    budget_shortfall,
                    met_physical_budget,
                )

            feasible = self._select_best_feasible_slots(
                typed_devices,
                slot_fractions,
                active_flags,
                weight_share,
                allocatable,
                min_total_budget=required_budget,
                use_fraction_exact=use_exact,
                min_slot_budget=min_slot_budget,
            )
            if feasible is not None:
                chosen_devices, vram_distribution = feasible
                candidate = self._make_candidate(
                    worker,
                    gpu_type,
                    chosen_devices,
                    vram_distribution,
                    plan,
                    overcommit=False,
                )
                return candidate, total_available, len(typed_devices), None, True

        return (
            None,
            total_available,
            len(typed_devices),
            budget_shortfall,
            met_physical_budget,
        )

    def find_single_worker_multi_gpu_candidates(  # noqa: C901
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        candidates: List[ModelInstanceScheduleCandidate] = []
        largest_worker_vram = 0
        largest_worker_gpu_count = 0
        conflict_msg: Optional[str] = None
        overcommit_msg: Optional[str] = None
        best_budget_shortfall: Optional[
            Tuple[int, int, int, int, ResolvedOmniMemoryPlan, bool]
        ] = None
        any_worker_met_budget = False

        workers_by_gpu_type = group_workers_by_gpu_type(workers)
        for gpu_type, workers_of_type in workers_by_gpu_type.items():
            for worker in workers_of_type:
                if not worker.status or not worker.status.gpu_devices:
                    continue
                platform = resolve_worker_omni_platform(worker, gpu_type)
                plan = self._plan_for_platform(platform)
                conflict = self._parallelism_conflict_message(plan)
                if conflict is not None:
                    conflict_msg = conflict
                    continue
                if plan.has_overcommitted_slot:
                    overcommit_msg = self._overcommitted_slot_message(plan)
                    continue
                target_gpu_count = self._effective_target_gpu_count(plan)
                allocatable = self._resource_view.allocatable(worker, gpu_type)

                candidate, worker_vram, gpu_count, shortfall, met_budget = (
                    self._match_multi_gpu_on_worker(
                        worker, gpu_type, plan, allocatable, target_gpu_count
                    )
                )
                if candidate is not None:
                    candidates.append(candidate)
                if met_budget:
                    any_worker_met_budget = True
                if shortfall is not None and (
                    best_budget_shortfall is None
                    or self._shortfall_rank(shortfall)
                    < self._shortfall_rank(best_budget_shortfall)
                ):
                    best_budget_shortfall = shortfall
                if worker_vram > largest_worker_vram:
                    largest_worker_vram = worker_vram
                    largest_worker_gpu_count = gpu_count

        if not candidates:
            if overcommit_msg is not None:
                self._event_collector.add(
                    EventLevelEnum.ERROR,
                    EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
                    str(ListMessageBuilder(overcommit_msg)),
                )
            elif not any_worker_met_budget and best_budget_shortfall is not None:
                budget, total_vram, slot_count, required, shortfall_plan, per_rank = (
                    best_budget_shortfall
                )
                self._event_collector.add(
                    EventLevelEnum.INFO,
                    EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
                    str(
                        ListMessageBuilder(
                            self._auto_budget_shortfall_message(
                                shortfall_plan,
                                slot_count,
                                budget,
                                total_vram,
                                required,
                                per_rank=per_rank,
                            )
                        )
                    ),
                )
            elif largest_worker_gpu_count >= 2:
                event_msg_list = ListMessageBuilder(
                    f"The largest available worker has {byte_to_gib(largest_worker_vram)} "
                    f"GiB allocatable VRAM across {largest_worker_gpu_count} GPUs."
                )
                self._event_collector.add(
                    EventLevelEnum.INFO,
                    EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
                    str(event_msg_list),
                )
            elif conflict_msg is not None:
                self._event_collector.add(
                    EventLevelEnum.ERROR,
                    EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
                    str(ListMessageBuilder(conflict_msg)),
                )
        return candidates
