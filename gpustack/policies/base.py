from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Literal, Optional, Tuple
from gpustack.schemas.models import (
    ComputedResourceClaim,
    ModelInstance,
    ModelInstanceSubordinateWorker,
)
from gpustack.schemas.workers import Worker

logger = logging.getLogger(__name__)


@dataclass
class ModelInstanceScore:
    model_instance: ModelInstance
    score: Optional[float] = None


@dataclass
class ModelInstanceScheduleCandidate:
    worker: Worker
    gpu_indexes: Optional[List[int]]
    computed_resource_claim: ComputedResourceClaim
    gpu_type: Optional[str] = None
    gpu_addresses: Optional[List[str]] = None
    score: Optional[float] = None
    overcommit: Optional[bool] = None

    # for multi-worker distributed scheduling
    subordinate_workers: Optional[List[ModelInstanceSubordinateWorker]] = None

    # Internal model VRAM claim and pretrained config from the resource-fit
    # selector. Used by evaluation/defaulting to derive remaining per-GPU KV
    # cache budget without re-fetching metadata or model weight sizes.
    estimated_vram_claim: Optional[int] = field(default=None, compare=False, repr=False)
    pretrained_config: Optional[Any] = field(default=None, compare=False, repr=False)
    # The VRAM the engine can use on each GPU, where it is less than the claim
    # reserves because other instances share the GPU.
    usable_vram_per_gpu: Optional[int] = field(default=None, compare=False, repr=False)
    # Pool-matching GPU indexes observed per worker when scheduling without
    # explicit gpu_indexes (gpu_type_selector). Used by locked admission to
    # verify the requested card count still exists in the same pool.
    eligible_gpu_indexes_by_worker: Optional[Dict[int, List[int]]] = field(
        default=None, compare=False, repr=False
    )
    validation_warnings: List[str] = field(
        default_factory=list, compare=False, repr=False
    )
    planned_ports: Optional[List[int]] = field(default=None, compare=False, repr=False)
    parallelism: Optional[Dict[str, int]] = field(
        default=None, compare=False, repr=False
    )
    vllm_executor_backend: Optional[Literal["mp", "ray"]] = field(
        default=None, compare=False, repr=False
    )

    def to_log_string(self) -> str:
        log_entries = [
            f"worker: '{self.worker.name}'",
        ]
        if self.gpu_indexes:
            log_entries.append(f"gpu_indexes: {self.gpu_indexes}")
        if self.gpu_addresses:
            log_entries.append(f"gpu_addresses: {self.gpu_addresses}")
        if self.computed_resource_claim.offload_layers:
            log_entries.append(
                f"offload_layers: {self.computed_resource_claim.offload_layers}"
            )
        if self.computed_resource_claim.tensor_split:
            log_entries.append(
                f"tensor_split: {self.computed_resource_claim.tensor_split}"
            )
        if self.overcommit:
            log_entries.append("overcommit: true")

        if self.subordinate_workers:
            sw_str = '), ('.join(
                [
                    f"worker_id: {sw.worker_id}, "
                    f"worker_name: {sw.worker_name}, "
                    f"worker_ip: {sw.worker_ip}, "
                    f"worker_ifname {sw.worker_ifname}, "
                    f"total_gpus: {sw.total_gpus}, "
                    f"gpu_indexes: {sw.gpu_indexes}, "
                    f"gpu_addresses: {sw.gpu_addresses}"
                    for sw in self.subordinate_workers
                ]
            )
            log_entries.append(f"subordinate_workers: [{sw_str}]")

        return ', '.join(log_entries)


@dataclass
class AllocationResource:
    ram: int
    vram: Dict[int, int]


@dataclass
class Allocatable(AllocationResource):
    cpu_millicores: Optional[int] = None


@dataclass
class Allocated(AllocationResource):
    cpu_millicores: int = 0
    vram_by_type: Dict[Optional[str], Dict[int, int]] = field(
        default_factory=dict, compare=False
    )
    """``vram`` split by GPU type, since GPUs of different types on one worker can
    share an index. Claims under ``None`` have no type and count against all."""

    def vram_for(self, gpu_type: Optional[str] = None) -> Dict[int, int]:
        """Sum the claims per index on GPUs of one type, or of any type."""
        if not gpu_type or not self.vram_by_type:
            return dict(self.vram)
        vram = dict(self.vram_by_type.get(None, {}))
        for index, claim in self.vram_by_type.get(gpu_type, {}).items():
            vram[index] = vram.get(index, 0) + claim
        return vram


@dataclass
class MemberResourceClaim:
    """What one member of a deployment costs, as a selector priced it.

    Read off the selector that has just run rather than computed again, so a
    refusal that quotes a figure and a breakdown that shows one cannot
    disagree about the same member. The group refusal path is the only caller:
    with no placement to read a claim off, this is the only honest source of
    "one prefill member wants 57.6 GiB".
    """

    vram: int
    ram: int


class WorkerFilter(ABC):
    @abstractmethod
    def filter(self, workers: List[Worker]) -> Tuple[List[Worker], List[str]]:
        """
        Filter workers suitable for scheduling.
        :return: A tuple containing:
                 - A list of workers that pass the filter.
                 - A list of messages why certain workers were filtered out.
        """
        pass


class WorkerFilterChain:
    def __init__(self, filters: List[WorkerFilter]):
        self.filters = filters

    async def filter(self, workers) -> Tuple[List[Worker], List[str]]:
        """
        Applies all filters sequentially to the list of workers.
        :param workers: The initial list of workers.
        :return: A tuple containing:
                 - The final list of workers that pass all filters.
                 - A list of messages for all workers filtered out across all filters.
        """
        messages = []
        for policy in self.filters:
            workers, filter_messages = await policy.filter(workers)
            messages.extend(filter_messages)
            if not workers:
                break
        return workers, messages


class ModelInstanceScorer(ABC):
    @property
    def max_score(self) -> Optional[float]:
        return getattr(self, "_max_score", None)

    @abstractmethod
    async def score_instances(
        self, instances: List[ModelInstance]
    ) -> List[ModelInstanceScore]:
        """
        Score the instances.
        :param instances: The list of instances to score.
        :return: A list of scored instances.
        """
        pass


class ScheduleCandidatesScorer(ABC):
    @property
    def score_ceiling(self) -> float:
        """The most this scorer can add to a single candidate.

        Not the same question as `ModelInstanceScorer.max_score`, which is a
        weight `ModelInstanceScoreChain` normalises by. `CandidateScoreChain`
        does not normalise -- it sums -- so a scorer that wants to outrank the
        rest of its chain has to know what the rest of its chain can pay, and
        that is what this answers. Used by the scale-up chain to size
        `PairingAffinityScorer`; see `_pairing_affinity_max_score`.

        The default reads `_max_score`, which is the ceiling for every scorer
        whose score is `ratio * _max_score` with `ratio <= 1` -- all of them
        today except `TopologyProximityScorer`, which multiplies by a layer
        depth and overrides this.
        """
        return float(getattr(self, "_max_score", 0.0) or 0.0)

    @abstractmethod
    async def score(
        self, candidates: List[ModelInstanceScheduleCandidate]
    ) -> List[ModelInstanceScheduleCandidate]:
        """
        Score the candidates.
        :param candidates: The list of candidates to score.
        :return: A list of scored candidates.
        """
        pass
