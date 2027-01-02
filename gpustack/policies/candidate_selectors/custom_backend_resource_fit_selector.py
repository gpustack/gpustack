import logging
from typing import Dict, List, Optional, Tuple

from gpustack.utils.inference_backend import ScopedBackendFamilies
from gpustack.policies.resource_view import ResourceView
from gpustack.policies.base import (
    ModelInstanceScheduleCandidate,
)
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    EVENT_ACTION_AUTO_SINGLE_GPU,
    EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
    EVENT_ACTION_DEFAULT,
    EVENT_ACTION_MANUAL_MULTI,
    RequestEstimateUsage,
    ScheduleCandidatesSelector,
)
from gpustack.policies.event_recorder.recorder import (
    EventCollector,
    EventLevelEnum,
    log_selector_info,
)
from gpustack.policies.utils import (
    ListMessageBuilder,
    group_workers_by_gpu_type,
    estimate_model_vram,
    get_ram_claim_from_model_env,
    sort_selected_workers_by_gpu_type_and_resource,
)
from gpustack.schemas.models import (
    ModelInstance,
    ROUTER_DEFAULT_MEMORY,
    ComputedResourceClaim,
    Model,
)
from gpustack.schemas.workers import Worker
from gpustack.config import Config
from gpustack.utils.command import find_last_parameter, flatten_to_argv, safe_split
from gpustack.utils.unit import byte_to_gib

logger = logging.getLogger(__name__)

EVENT_ACTION_RESOURCE_ESTIMATION = "backend_resource_estimation_msg"
EVENT_ACTION_CPU_ONLY = "backend_cpu_only_scheduling_msg"

# Parameters that mean "this process will take THIS FRACTION OF THE WHOLE CARD
# up front", regardless of what the weights need. Both engines behave that way
# and both are reachable through a custom backend, which is how a member gets
# booked at its weights and then takes most of the card.
#
# Unaccounted, a group is admitted against memory the ledger calls free and a
# member then dies of `torch.OutOfMemoryError`: the process holds its declared
# fraction of the card rather than the weights the ledger booked.
#
# **Only a declared one is read, and the gap that leaves is deliberate.** A
# custom backend that runs a vLLM image without writing the flag still takes
# vLLM's 0.9 default and is still booked at its weights -- this does not
# prevent that. The alternative is worse: nothing here can tell from an image
# name which engine is inside, and assuming the default would make every
# backend that does NOT pre-allocate ask for most of a card, turning
# schedulable deployments unschedulable for a guess. An operator closes this
# by writing the parameter out, which is also the only evidence that would
# justify acting on it.
#
# PD is where the accounted half bites hardest: a group puts three to five
# members on the cards a plain deployment puts one on, so one member's
# understatement is multiplied by the group.
_WHOLE_CARD_FRACTION_PARAMETERS = (
    "gpu-memory-utilization",  # vLLM
    "mem-fraction-static",  # SGLang
)


class CustomBackendResourceFitSelector(ScheduleCandidatesSelector):
    """
    Resource fit selector for custom backends.

    This selector:
    - Estimates resource requirements for custom backends
    - Finds suitable workers based on resource availability
    - Supports both GPU and CPU-only deployments
    """

    supports_idle_profile_reuse: bool = True

    def __init__(
        self,
        cfg: Config,
        model: Model,
        model_instances: List[ModelInstance],
        cpu_only: bool = False,
        ram_claim: Optional[int] = None,
        *,
        backend_family: Optional[str] = None,
        families_by_owner: Optional[ScopedBackendFamilies] = None,
        resource_view: ResourceView,
        cpu_millicores: Optional[int] = None,
    ):
        super().__init__(
            cfg,
            model,
            model_instances,
            resource_view=resource_view,
            backend_family=backend_family,
            families_by_owner=families_by_owner,
        )
        self._event_collector = EventCollector(model, logger)
        self._messages = []

        # Estimated resource requirements
        self._vram_claim = 0
        self._ram_claim = 0
        # The reservation a group's refusal quotes, filled in as the scans
        # below prove candidates. Zero means nothing was sized, and
        # `get_resource_claim` then falls back to the weights estimate.
        self._reserved_vram = 0

        # Set for workloads that require neither accelerators nor model weights.
        # Distinct from `cpu_offloading`, which means "GPU placement preferred,
        # CPU acceptable": the GPU paths must not be tried, because they would
        # reserve a card the workload will never use.
        self._cpu_only = cpu_only

        # The accelerator-free role's declared memory, resolved by the caller
        # because `resources` is a role-OWN field and this selector is handed a
        # model that has already been projected. None means "nothing declared",
        # and the router floor applies.
        self._declared_ram_claim = ram_claim
        self._cpu_millicores = cpu_millicores

        # None when the model declares no such parameter, which is the case
        # this must not disturb: a custom backend that is neither vLLM nor
        # SGLang has no whole-card behaviour to model, and inventing one would
        # make every one of them ask for most of a card.
        self._whole_card_fraction = self._find_whole_card_fraction()

        self._set_gpu_count()

    def _declared_arguments(self) -> List[str]:
        """Every token the engine will be handed, in the order it gets them.

        `run_command` is a string the worker splits, and a malformed one is
        the worker's to refuse at start-up rather than this pass's to fail on:
        an unbalanced quote here costs the command's half of the reading and
        leaves the parameters' half intact.
        """
        tokens: List[str] = []
        command = getattr(self._model, "run_command", None)
        if command:
            try:
                tokens.extend(safe_split(command))
            except ValueError:
                pass
        tokens.extend(flatten_to_argv(self._model.backend_parameters))
        return tokens

    def _find_whole_card_fraction(self) -> Optional[float]:
        """The fraction of each card this member will take up front, if it says.

        Only an explicitly declared value. A custom backend is by definition an
        engine GPUStack does not model, so assuming vLLM's 0.9 default when the
        flag is absent would be a guess applied to backends that never
        pre-allocate anything.

        Read from the whole command line rather than from `backend_parameters`
        alone. A custom backend's invocation is `run_command` first and those
        parameters after it, and writing engine flags straight into the
        command is the ordinary way to use one -- so looking at only half of
        what the engine is handed missed declarations that were made plainly.
        """
        # The LAST occurrence, because that is the one argparse hands the
        # engine: a repeated flag means the later value wins, and reserving
        # from the earlier one would admit a member whose real reservation
        # does not fit. Which also fixes the order the two halves go in: the
        # parameters are appended after the command, so a flag in both places
        # resolves to the parameters' value. (The older selectors read the
        # first; they predate `find_last_parameter` and changing them would
        # move placement for deployments that already run.)
        raw = find_last_parameter(
            self._declared_arguments(),
            list(_WHOLE_CARD_FRACTION_PARAMETERS),
            tokenized=True,
        )
        if raw is None:
            return None
        try:
            fraction = float(raw)
        except (TypeError, ValueError):
            return None
        # Out-of-range is the engine's argument to reject, not this one's to
        # act on: clamping would book a number the engine will never honour.
        return fraction if 0 < fraction <= 1 else None

    def _vram_claim_on(self, gpu_device) -> int:
        """This member's claim on one card.

        The larger of what the weights need and what the engine will seize.
        The maximum rather than the fraction alone because the two answer
        different questions and either can be the binding one -- a fraction
        below what the weights need would under-book a model that does not
        fit, which is the failure this is fixing, pointed the other way.
        """
        if self._whole_card_fraction is None:
            return self._vram_claim
        total = getattr(getattr(gpu_device, "memory", None), "total", None) or 0
        return max(self._vram_claim, int(total * self._whole_card_fraction))

    def get_messages(self) -> List[str]:
        if self._cpu_only:
            return self.get_notes()
        return self.get_notes() + self._get_gpu_count_messages(
            self._gpu_count, {}, allow_distributed=False
        )

    def get_notes(self) -> List[str]:
        return self._messages

    def _should_check_vision_tp_divisibility(self) -> bool:
        return False

    def _set_messages(self):
        """Aggregate event messages into a compact diagnostic string list (similar to vLLM, without utilization)."""
        if self._messages:
            return

        event_messages = {
            EVENT_ACTION_DEFAULT: "",
            EVENT_ACTION_MANUAL_MULTI: "",
            EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU: "",
            EVENT_ACTION_AUTO_SINGLE_GPU: "",
            EVENT_ACTION_CPU_ONLY: "",
            EVENT_ACTION_RESOURCE_ESTIMATION: "",
        }

        for event in self._event_collector.events:
            if event.action in event_messages:
                event_messages[event.action] = event.message

        messages = event_messages[EVENT_ACTION_DEFAULT] + "\n"
        for action in [
            EVENT_ACTION_MANUAL_MULTI,
            EVENT_ACTION_CPU_ONLY,
            EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
            EVENT_ACTION_AUTO_SINGLE_GPU,
            # Fallback when no specific path message exists
            EVENT_ACTION_RESOURCE_ESTIMATION,
        ]:
            if event_messages[action]:
                messages += event_messages[action]
                break

        self._messages.append(messages)

    async def select_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Get schedule candidates that fit the GPU resources requirement.
        """
        if self._cpu_only:
            # Deliberately not estimated. `estimate_model_vram` sizes the
            # model's weights, and this service never loads them — a router
            # proxies requests to the members that do. Estimating anyway is
            # not merely wasted work: it is what made a router ask for the
            # weights' worth of VRAM and sit unschedulable on a full host.
            self._vram_claim = 0
            self._ram_claim = ROUTER_DEFAULT_MEMORY
        else:
            self._record_gpu_count_workers(workers)
            # Estimate VRAM requirements using actual model weight
            self._vram_claim = await estimate_model_vram(
                self._model,
                self._config.huggingface_token,
                workers,
                backend_family=self._backend_family,
            )

            # Estimate RAM requirements (conservative estimate)
            self._ram_claim = max(
                int(self._vram_claim * 0.1), 2 * 1024**3
            )  # At least 2GB RAM

        # A CPU-only role's explicit resources take priority over model-level env.
        declared_ram = (
            self._declared_ram_claim
            if self._cpu_only and self._declared_ram_claim is not None
            else get_ram_claim_from_model_env(self._model)
        )
        if declared_ram is not None:
            self._ram_claim = declared_ram

        log_selector_info(
            logger,
            "Calculated resource claim for model %s, VRAM claim: %s, RAM claim: %s",
            self._model.readable_source,
            self._vram_claim,
            self._ram_claim,
        )

        # Default message (VRAM/RAM claims)
        default_msg_list = ListMessageBuilder(
            f"The model requires approximately {byte_to_gib(self._vram_claim)} GiB of VRAM"
            f" and {byte_to_gib(self._ram_claim)} GiB of RAM."
        )
        self._event_collector.add(
            EventLevelEnum.INFO,
            EVENT_ACTION_DEFAULT,
            str(default_msg_list),
        )

        # Try different candidate selection strategies
        if self._cpu_only:
            # The only path. Listing the GPU ones first and relying on them
            # finding nothing would place the router on a card whenever one
            # happened to be free.
            candidate_functions = [self._find_cpu_only_candidates]
        else:
            candidate_functions = [
                self.find_manual_gpu_selection_candidates,
                self.find_single_worker_single_gpu_candidates,
                self.find_single_worker_multi_gpu_candidates,
            ]

            # Add CPU-only candidates if supported and no GPU label selector is set
            if self._model.cpu_offloading and not (
                self._model.gpu_selector and self._model.gpu_selector.label_selector
            ):
                candidate_functions.append(self._find_cpu_only_candidates)

        for candidate_func in candidate_functions:
            if self.should_skip_candidate_func(candidate_func):
                continue

            logger.debug(
                f"Custom backend for model {self._model.readable_source}, "
                f"trying candidate selector: {candidate_func.__name__}"
            )

            candidates = candidate_func(workers)
            if candidates:
                self._record_gpu_count_result(candidates)
                # Prepare diagnostic messages for the user
                self._set_messages()
                return candidates

        # No suitable candidates found
        self._add_no_candidates_message()
        self._set_messages()
        return []

    def should_skip_candidate_func(self, candidate_func) -> bool:
        # Skip conditions for manual GPU selection.
        if (
            self._selected_gpu_workers
            and candidate_func != self.find_manual_gpu_selection_candidates
        ):
            return True

        if (
            not self._cpu_only
            and self._model.gpu_selector
            and self._model.gpu_selector.label_selector
            and candidate_func == self._find_cpu_only_candidates
        ):
            return True

        if self._gpu_count and not self._selected_gpu_workers:
            if (
                self._gpu_count > 1
                and candidate_func == self.find_single_worker_single_gpu_candidates
            ):
                return True
            if (
                self._gpu_count == 1
                and candidate_func == self.find_single_worker_multi_gpu_candidates
            ):
                return True

        return False

    def _find_manual_candidates_with_fraction(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """Evaluate manual GPU selection directly against final fraction+weight claims."""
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
        overcommit: List[tuple] = []
        fraction = self._whole_card_fraction or 0.0

        for gpu_type, workers_of_type in selected_workers_by_gpu_type.items():
            for worker in workers_of_type:
                devices = list(worker.status.gpu_devices or [])
                slot_count = self._gpu_count if self._gpu_count > 0 else len(devices)
                if len(devices) < slot_count or slot_count <= 0:
                    continue
                allocatable = self._resource_view.allocatable(worker, gpu_type)
                vram_per_gpu = self._vram_claim // slot_count
                device_entries = []
                for dev in devices:
                    total = getattr(getattr(dev, "memory", None), "total", None) or 0
                    claim = max(int(total * fraction), vram_per_gpu)
                    avail = allocatable.vram.get(dev.index, 0)
                    device_entries.append((dev, claim, avail, max(0, claim - avail)))

                if slot_count == 1:
                    combos = [[entry] for entry in device_entries]
                else:
                    # Prefer devices with zero deficit and largest headroom.
                    ordered = sorted(
                        device_entries,
                        key=lambda e: (e[3], -(e[2] - e[1])),
                    )
                    combos = [ordered[:slot_count]]

                for combo in combos:
                    combo_sorted = sorted(combo, key=lambda e: e[0].index)
                    vram_claims = {e[0].index: e[1] for e in combo_sorted}
                    deficit = sum(e[3] for e in combo_sorted)
                    ram_ok = allocatable.ram >= self._ram_claim
                    self._reserved_vram = max(
                        self._reserved_vram, sum(vram_claims.values())
                    )
                    candidate = ModelInstanceScheduleCandidate(
                        worker=worker,
                        gpu_type=gpu_type,
                        gpu_indexes=[e[0].index for e in combo_sorted],
                        computed_resource_claim=ComputedResourceClaim(
                            ram=self._ram_claim,
                            vram=vram_claims,
                            vram_utilization=fraction,
                        ),
                        overcommit=(deficit > 0 or not ram_ok),
                    )
                    if not candidate.overcommit:
                        non_overcommit.append(candidate)
                    else:
                        overcommit.append((deficit, candidate))

        if non_overcommit:
            return non_overcommit
        if self._model.replicas > 1:
            self._event_collector.add(
                EventLevelEnum.INFO,
                EVENT_ACTION_MANUAL_MULTI,
                str(
                    ListMessageBuilder(
                        f"Found {len(overcommit)} candidate, manual scheduling for "
                        "multi-replica model instances does not allow overcommit."
                    )
                ),
            )
            return []
        if overcommit:
            overcommit.sort(key=lambda item: item[0])
            best = overcommit[0][1]
            best.overcommit = True
            self._event_collector.add(
                EventLevelEnum.INFO,
                EVENT_ACTION_MANUAL_MULTI,
                str(
                    ListMessageBuilder(
                        f"Selected GPUs {best.gpu_indexes} on worker {best.worker.name} "
                        "do not have enough allocatable VRAM/RAM."
                    )
                ),
            )
            return [best]
        return []

    def find_manual_gpu_selection_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        # Single worker scenarios
        if self._selected_gpu_workers and len(self._selected_gpu_workers) == 1:
            if self._whole_card_fraction is not None:
                return self._find_manual_candidates_with_fraction(workers)
            request = RequestEstimateUsage(
                ram=self._ram_claim,
                vram=self._vram_claim,
            )
            return self._find_manual_gpu_selection_candidates(
                workers, {"*": 0}, request, self._event_collector
            )

        # Multi-worker scenarios are not supported for custom backends
        elif self._selected_gpu_workers and len(self._selected_gpu_workers) > 1:
            # Record unsupported manual multi-worker selection
            self._event_collector.add(
                EventLevelEnum.ERROR,
                EVENT_ACTION_MANUAL_MULTI,
                str(
                    ListMessageBuilder(
                        "Manual GPU selection across multiple workers is not supported for custom backends."
                    )
                ),
            )
        return []

    def find_single_worker_single_gpu_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Find candidates using a single GPU on a single worker.
        """
        candidates = []
        largest_vram = 0

        workers_by_gpu_type = group_workers_by_gpu_type(workers)
        for gpu_type, workers_of_type in workers_by_gpu_type.items():
            for worker in workers_of_type:
                if not worker.status or not worker.status.gpu_devices:
                    continue

                allocatable = self._resource_view.allocatable(worker, gpu_type)

                for gpu_device in worker.status.gpu_devices:
                    gpu_index = gpu_device.index

                    # Check if GPU has enough VRAM
                    if gpu_index in allocatable.vram:
                        available_vram = allocatable.vram[gpu_index]
                        claim = self._vram_claim_on(gpu_device)

                        if available_vram >= claim:
                            # What a group's refusal quotes, the same way the
                            # vLLM and SGLang selectors record it: the
                            # reservation, not the weights estimate. Without it
                            # a fraction-declaring backend is reported at the
                            # smaller of the two numbers.
                            self._reserved_vram = max(self._reserved_vram, claim)
                            # Check RAM requirement
                            if allocatable.ram >= self._ram_claim:
                                candidate = self._create_single_gpu_candidate(
                                    worker,
                                    [gpu_index],
                                    {gpu_index: claim},
                                    gpu_type,
                                )
                                candidates.append(candidate)
                        largest_vram = max(largest_vram, available_vram)

        if not candidates:
            # Add diagnostic message similar to vLLM single GPU path (without utilization)
            event_msg = ListMessageBuilder(
                f"The current available GPU only has {byte_to_gib(largest_vram)} GiB allocatable VRAM."
            )
            self._event_collector.add(
                EventLevelEnum.INFO,
                EVENT_ACTION_AUTO_SINGLE_GPU,
                str(event_msg),
            )
        return candidates

    def find_single_worker_multi_gpu_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Find candidates using multiple GPUs on a single worker.
        """
        candidates = []
        largest_worker_vram = 0
        largest_worker_gpu_count = 0

        target_gpu_count = (
            self._gpu_count
            if self._gpu_count and not self._selected_gpu_workers
            else None
        )
        min_gpus = target_gpu_count if target_gpu_count is not None else 2

        workers_by_gpu_type = group_workers_by_gpu_type(workers)
        for gpu_type, workers_of_type in workers_by_gpu_type.items():
            for worker in workers_of_type:
                if not worker.status or not worker.status.gpu_devices:
                    continue

                if len(worker.status.gpu_devices) < min_gpus:
                    continue  # Need at least min_gpus for multi-GPU

                allocatable = self._resource_view.allocatable(worker, gpu_type)

                # Try to distribute VRAM across multiple GPUs
                available_gpus = []
                total_available_vram = 0

                claim_by_index: Dict[int, int] = {}
                for gpu_device in worker.status.gpu_devices:
                    gpu_index = gpu_device.index
                    if gpu_index not in allocatable.vram:
                        continue
                    available_vram = allocatable.vram[gpu_index]
                    if self._whole_card_fraction is not None:
                        # A card that cannot hold its own share is not part of
                        # this candidate. The sum alone would let a roomy card
                        # cover a nearly full one, and the distribution below
                        # then books the full per-card claim against memory the
                        # ledger says is taken -- admitted here, OOM at startup.
                        claim = self._vram_claim_on(gpu_device)
                        if available_vram < claim:
                            continue
                        claim_by_index[gpu_index] = claim
                    available_gpus.append((gpu_index, available_vram))
                    total_available_vram += available_vram

                selected_gpus = (
                    sorted(available_gpus, key=lambda item: item[1], reverse=True)[
                        :target_gpu_count
                    ]
                    if target_gpu_count is not None
                    else available_gpus
                )
                considered_vram = (
                    sum(vram for _, vram in selected_gpus)
                    if target_gpu_count is not None
                    else total_available_vram
                )
                considered_gpu_count = len(selected_gpus)
                if self._whole_card_fraction is None:
                    selected_gpus = self._gpus_holding_even_share(
                        selected_gpus, fixed_count=target_gpu_count is not None
                    )
                selected_vram = sum(vram for _, vram in selected_gpus)

                # Per card, not the weights split across them: the fraction is
                # what each engine rank seizes on the card it runs on, so a
                # four-way split does not make it a quarter each. Without a
                # declared fraction there is nothing per-card to claim, and the
                # weights are split as they always were -- booking the whole
                # estimate on every card would reserve it N times over.
                required_vram = (
                    sum(claim_by_index[idx] for idx, _ in selected_gpus)
                    if self._whole_card_fraction is not None
                    else self._vram_claim
                )

                # Check if total VRAM is sufficient
                if selected_vram >= required_vram and len(selected_gpus) >= min_gpus:
                    # Check RAM requirement
                    if allocatable.ram >= self._ram_claim:
                        # Distribute VRAM evenly across GPUs
                        gpu_indexes = [gpu[0] for gpu in selected_gpus]
                        vram_per_gpu = self._vram_claim // len(gpu_indexes)
                        vram_distribution = {
                            idx: max(vram_per_gpu, claim_by_index.get(idx, 0))
                            for idx in gpu_indexes
                        }

                        self._reserved_vram = max(
                            self._reserved_vram, sum(vram_distribution.values())
                        )
                        candidate = self._create_multi_gpu_candidate(
                            worker, gpu_indexes, vram_distribution, gpu_type
                        )
                        candidates.append(candidate)
                # Track largest worker VRAM for diagnostics
                if considered_vram > largest_worker_vram:
                    largest_worker_vram = considered_vram
                    largest_worker_gpu_count = considered_gpu_count

        if not candidates and largest_worker_gpu_count >= 2:
            # Only emit the multi-GPU diagnostic when at least one worker with
            # >=2 GPUs was actually considered; otherwise this message would
            # report "0.0 GiB across 0 GPUs" and mask the more relevant
            # single-GPU diagnostic.
            event_msg_list = ListMessageBuilder(
                f"The largest available worker has {byte_to_gib(largest_worker_vram)} GiB allocatable VRAM across {largest_worker_gpu_count} GPUs."
            )
            self._event_collector.add(
                EventLevelEnum.INFO,
                EVENT_ACTION_AUTO_SINGLE_WORKER_MULTI_GPU,
                str(event_msg_list),
            )
        return candidates

    def _gpus_holding_even_share(
        self, gpus: List[Tuple[int, int]], fixed_count: bool
    ) -> List[Tuple[int, int]]:
        """The cards to split the weights over evenly, each with room for its share.

        Without a declared fraction the weights are divided evenly across the
        cards, so every card has to hold its own share; enough memory in total
        is not enough. With a fixed card count the share is fixed too, and one
        card short of it rules the set out. Otherwise the cards with the least
        room are dropped until the rest each hold the larger share, which keeps
        the widest set that fits.

        Args:
            gpus: (GPU index, allocatable VRAM) pairs, in placement order.
            fixed_count: Whether the number of cards was requested.
        Returns:
            The cards that hold their share, in the given order, or an empty
            list when no set of them does.
        """
        if not gpus:
            return []
        ranked = sorted(gpus, key=lambda item: item[1], reverse=True)
        counts = [len(ranked)] if fixed_count else range(len(ranked), 0, -1)
        for count in counts:
            share = self._vram_claim // count
            if ranked[count - 1][1] >= share:
                kept = {index for index, _ in ranked[:count]}
                return [gpu for gpu in gpus if gpu[0] in kept]
        return []

    def _find_cpu_only_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Find candidates for CPU-only inference.
        """
        candidates = []
        cpu_refusals = []

        for worker in workers:
            allocatable = self._resource_view.allocatable(worker)
            cpu = allocatable.cpu_millicores
            if self._cpu_millicores is not None and (
                cpu is None or cpu < self._cpu_millicores
            ):
                capacity = "unavailable" if cpu is None else f"{cpu}m available"
                cpu_refusals.append(
                    f"Worker {worker.name}: CPU capacity {capacity}; "
                    f"the Router needs {self._cpu_millicores}m.\n"
                )
                continue

            # Check if worker has enough RAM for CPU inference
            if allocatable.ram >= self._ram_claim:
                candidate = self._create_cpu_only_candidate(worker)
                candidates.append(candidate)
            else:
                # Add CPU-only diagnostic message
                event_msg = ListMessageBuilder(
                    f"CPU-only inference is supported. Requires at least {byte_to_gib(self._ram_claim)} GiB RAM."
                )
                self._event_collector.add(
                    EventLevelEnum.INFO,
                    EVENT_ACTION_CPU_ONLY,
                    str(event_msg),
                )

        if cpu_refusals:
            cpu_refusals = (
                cpu_refusals
                if len(cpu_refusals) <= 5
                else [
                    *cpu_refusals[:5],
                    f"{len(cpu_refusals) - 5} more CPU refusals.\n",
                ]
            )
            logger.debug("Router CPU refusals: %s", "".join(cpu_refusals).rstrip())
            self._set_messages()
            self._messages.extend(cpu_refusals)
        return candidates

    def _create_single_gpu_candidate(
        self,
        worker: Worker,
        gpu_indexes: List[int],
        vram_distribution: Dict[int, int],
        gpu_type: Optional[str] = None,
    ) -> ModelInstanceScheduleCandidate:
        """
        Create a single GPU candidate.
        """
        computed_resource_claim = ComputedResourceClaim(
            ram=self._ram_claim,
            vram=vram_distribution,
        )

        return ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_type=gpu_type,
            gpu_indexes=gpu_indexes,
            computed_resource_claim=computed_resource_claim,
        )

    def _create_multi_gpu_candidate(
        self,
        worker: Worker,
        gpu_indexes: List[int],
        vram_distribution: Dict[int, int],
        gpu_type: Optional[str] = None,
    ) -> ModelInstanceScheduleCandidate:
        """
        Create a multi-GPU candidate.
        """
        computed_resource_claim = ComputedResourceClaim(
            ram=self._ram_claim,
            vram=vram_distribution,
        )

        return ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_type=gpu_type,
            gpu_indexes=gpu_indexes,
            computed_resource_claim=computed_resource_claim,
        )

    def _create_cpu_only_candidate(
        self, worker: Worker
    ) -> ModelInstanceScheduleCandidate:
        """
        Create a CPU-only candidate.
        """
        computed_resource_claim = ComputedResourceClaim(
            ram=self._ram_claim,
            vram={},  # No VRAM for CPU-only
            cpu_millicores=self._cpu_millicores,
        )

        return ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_indexes=None,  # No GPUs for CPU-only
            computed_resource_claim=computed_resource_claim,
        )

    def _add_no_candidates_message(self):
        """
        Add message when no suitable candidates are found.
        """
        vram_gb = byte_to_gib(self._vram_claim)
        ram_gb = byte_to_gib(self._ram_claim)

        message = (
            f"No suitable workers found. "
            f"Required VRAM {vram_gb:.1f} GiB, RAM {ram_gb:.1f} GiB."
        )
        self._event_collector.add(
            EventLevelEnum.INFO,
            EVENT_ACTION_RESOURCE_ESTIMATION,
            str(ListMessageBuilder(message)),
        )
