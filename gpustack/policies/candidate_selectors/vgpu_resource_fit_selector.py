import logging
import math
import re
from typing import Dict, List, Mapping, Optional, Tuple

from gpustack.utils.inference_backend import ScopedBackendFamilies
from gpustack.policies.resource_view import ResourceView
from gpustack.config.config import Config
from gpustack.policies.base import (
    ModelInstanceScheduleCandidate,
)
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    ScheduleCandidatesSelector,
)
from gpustack.policies.utils import (
    estimate_model_vram,
    get_model_ram_claim,
    get_ram_claim_from_model_env,
    get_vram_claim_from_model_env,
)
from gpustack.scheduler.calculator import (
    GPUOffloadEnum,
    MemoryEstimate,
    calculate_gguf_model_resource_claim,
)
from gpustack.utils.command import GGUF_GPU_LAYER_ALIASES, find_last_parameter
from gpustack.utils.convert import safe_int
from gpustack.utils.unit import byte_to_gib
from gpustack.schemas.gpu_instance_types import (
    GPUInstanceType,
    GPUInstanceTypeDetail,
)
from gpustack.schemas.models import (
    ModelInstance,
    ComputedResourceClaim,
    GPUTypeSelector,
    Model,
    ModelInstanceSubordinateWorker,
    is_gguf_model,
)
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.principals import PLATFORM_PRINCIPAL_NAME
from gpustack.schemas.workers import Worker
from gpustack.server.db import async_session
from gpustack.utils.resource_usage import parse_quantity_to_mib

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024


def _explicit_gguf_gpu_layers(model: Model) -> Optional[int]:
    """Return an explicit non-negative --gpu-layers / -ngl override, if set."""
    if not model.backend_parameters:
        return None
    raw = find_last_parameter(model.backend_parameters, GGUF_GPU_LAYER_ALIASES)
    if not raw:
        return None
    layers = safe_int(raw, default=None)
    if layers is not None and layers >= 0:
        return layers
    return None


def _select_gguf_estimate_item(
    items: List[MemoryEstimate], gpu_layers: Optional[int]
) -> Optional[MemoryEstimate]:
    if not items:
        return None
    total_layers = items[-1].offloadLayers
    if gpu_layers is None or total_layers is None:
        return items[-1]
    target_layers = min(gpu_layers, total_layers)
    return next(
        (item for item in items if item.offloadLayers == target_layers),
        items[-1],
    )


def _gpu_type_label(
    selector: "GPUTypeSelector", detail: Optional[GPUInstanceTypeDetail]
) -> str:
    """
    The GPU type name a scheduling message should show: the observed product
    name the UI headlines the type with, falling back to the manufacturer and
    then to the InstanceType resource name when the operator has not
    backfilled the hardware detail. The product is not prefixed with the
    manufacturer: it commonly already carries the vendor name, e.g.
    "NVIDIA-GeForce-RTX-4090".
    """
    if detail is not None:
        if detail.product:
            return detail.product
        if detail.manufacturer:
            return detail.manufacturer
    return selector.type


def _normalize_device_name(name: str) -> str:
    """
    Normalize a GPU device/product name for comparison, e.g.
    "NVIDIA A100-SXM4-40GB" and "A100-SXM4-40GB" both normalize
    with lowercase alnum tokens separated by single spaces.
    """
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _device_matches_pool(
    vendor: str, device_name: str, detail: GPUInstanceTypeDetail
) -> bool:
    """
    Check whether a worker GPU device belongs to the InstanceType pool:
    same manufacturer, and the product name matches after normalization
    (worker names carry a vendor prefix the pool product may omit).
    """
    if not detail.manufacturer or not detail.product:
        return False
    if vendor.lower() != detail.manufacturer.lower():
        return False
    device_norm = _normalize_device_name(device_name)
    product_norm = _normalize_device_name(detail.product)
    # Token-boundary suffix: the worker name may carry a vendor prefix the
    # pool product omits ("nvidia h100 80gb hbm3" vs "h100 80gb hbm3"), but a
    # bare endswith would also match a longer product on its tail token
    # ("tesla a2100" vs "100").
    return device_norm == product_norm or device_norm.endswith(" " + product_norm)


def _allowed_accelerator_index(
    accelerator: dict, allowed: Mapping[int, str], indexes_by_uuid: Mapping[str, int]
) -> Optional[int]:
    """Match Devices status using the IDs or indexes the operator will require."""
    uuid = accelerator.get("id")
    if uuid and indexes_by_uuid:
        return indexes_by_uuid.get(uuid)
    index = accelerator.get("index")
    return index if index in allowed else None


def _node_serves_claim(
    devices: Optional[dict],
    detail: GPUInstanceTypeDetail,
    profile: Optional[str],
    allowlist: Optional[Mapping[int, str]] = None,
    cards_per_member: int = 1,
) -> bool:
    """Whether this node's ``Devices`` can take one claim on the pool.

    Two facts have to line up, per accelerator group belonging to the pool:

    - the mode the claim needs is enabled on the node. ``spec.groups[].
      acceleratorSlicedDetail.logical.count`` says software slicing is on;
      ``.physical.count`` says hardware partitioning is, and the claim's profile
      has to be among ``.physical.profiles``. Enablement is all that is checked
      — on Kubernetes the partitions are cut on demand by the operator's
      device-manager, so a MIG-enabled card carries no instances until a
      workload asks for one, and a profile that is offered is one that can
      still be created.
    - enough eligible accelerators have room: ``status.groups[].
      accelerators[].remaining`` above zero. Where the operator allocation is
      constrained, only cards it is allowed to allocate count toward capacity.

    A node with no Devices at all is not a node this cluster manages devices
    for, so it cannot serve the claim.
    """
    if not devices:
        return False
    status_groups = {
        group.get("id"): group
        for group in ((devices.get("status") or {}).get("groups") or [])
    }
    indexes_by_uuid = (
        {uuid: index for index, uuid in allowlist.items()}
        if allowlist and all(allowlist.values())
        else {}
    )
    available = set()
    for group in (devices.get("spec") or {}).get("groups") or []:
        if not _device_matches_pool(
            group.get("manufacturer") or "", group.get("name") or "", detail
        ):
            continue
        sliced = group.get("acceleratorSlicedDetail") or {}
        if profile:
            physical = sliced.get("physical") or {}
            if not physical.get("count"):
                continue
            if not any(
                p.get("name") == profile for p in physical.get("profiles") or []
            ):
                continue
        elif not (sliced.get("logical") or {}).get("count"):
            continue
        status_group = status_groups.get(group.get("id")) or {}
        for accelerator in status_group.get("accelerators") or []:
            if (accelerator.get("remaining") or 0) <= 0:
                continue
            if allowlist is not None:
                index = _allowed_accelerator_index(
                    accelerator, allowlist, indexes_by_uuid
                )
            else:
                index = accelerator.get("index")
                if index is None:
                    index = accelerator.get("id")
            if index is not None:
                available.add(index)
            if len(available) >= cards_per_member:
                return True
    return False


class VGPUResourceFitSelector(ScheduleCandidatesSelector):
    """
    Candidate selector for models with ``gpu_type_selector``: schedule onto
    workers whose GPUs belong to the selected operator InstanceType pool,
    exactly one slice (or whole card / partition) per worker, without
    card-level GPU index selection.
    """

    def __init__(
        self,
        config: Config,
        model: Model,
        model_instances: List[ModelInstance],
        *,
        resource_view: ResourceView,
        backend_family: Optional[str] = None,
        families_by_owner: Optional[ScopedBackendFamilies] = None,
    ):
        super().__init__(
            config,
            model,
            model_instances,
            resource_view=resource_view,
            backend_family=backend_family,
            families_by_owner=families_by_owner,
        )
        self._messages: List[str] = []
        self._vram_claim = 0
        self._ram_claim = 0
        self._slice_vram = 0

    def get_messages(self) -> List[str]:
        return self._messages

    def _should_check_vision_tp_divisibility(self) -> bool:
        return False

    def _cards_per_member(self) -> int:
        """How many of the pool's cards one member occupies on its host.

        One, because a vGPU member is one slice of one card. A subclass whose
        member takes several says so here, and the pool filter below then
        counts rather than merely looking -- a node with two of the pool's
        cards can never serve a four-card member, whatever is free on it.
        """
        return 1

    def _member_vram_capacity(self) -> int:
        """How much VRAM one member of this deployment can be given here.

        One slice, because that is what a vGPU member takes. A subclass whose
        member takes several of them says so by overriding this -- the fit
        below compares the whole member's claim, and measuring a four-card
        member against one card's worth sends it down the spread-across-hosts
        branch it can never use.
        """
        return self._slice_vram

    async def select_candidates(
        self, workers: List[Worker]
    ) -> List[ModelInstanceScheduleCandidate]:
        selector = self._model.gpu_type_selector
        if not selector:
            return []

        detail = await self._get_instance_type_detail(selector)
        if detail is None:
            self._messages = [
                f"GPU Type '{selector.type}' is not available in the model's cluster."
            ]
            return []

        label = _gpu_type_label(selector, detail)

        card_vram = self._get_card_vram(detail)
        if card_vram <= 0:
            self._messages = [
                f"GPU Type '{label}' does not report its accelerator memory."
            ]
            return []

        self._slice_vram = self._get_slice_vram(selector, detail, card_vram)
        if self._slice_vram <= 0:
            self._messages = [
                f"GPU Type '{label}' has no profile named "
                f"'{selector.accelerator_partitioned_profile}'."
            ]
            return []

        pool_workers = [w for w in workers if self._worker_matches_pool(w, detail)]
        if not pool_workers:
            self._messages = [f"No workers have GPUs matching GPU Type '{label}'."]
            return []

        allowlists = self._operator_gpu_allowlists(pool_workers, detail)
        pool_workers = [
            worker
            for worker in pool_workers
            if worker.id not in allowlists
            or len(allowlists[worker.id]) >= self._cards_per_member()
        ]
        if not pool_workers:
            self._messages = [
                f"No workers have enough eligible GPUs matching GPU Type '{label}' "
                "outside resource reservations."
            ]
            return []

        # A worker's own inventory says which cards it has, not which slicing
        # modes the cluster enabled on them nor what is left — and on Kubernetes
        # this fit only picks the worker, after which the node-side scheduler
        # has the final say. Pick against the cluster's Devices so the pick and
        # that final say agree; otherwise the workload lands on a node that
        # never advertises the resource and sits Pending with nothing to report.
        profile = selector.accelerator_partitioned_profile
        devices_by_node = await self._load_cluster_devices()
        matching_workers = (
            pool_workers
            if devices_by_node is None
            else [
                w
                for w in pool_workers
                if _node_serves_claim(
                    devices_by_node.get(w.name),
                    detail,
                    profile,
                    allowlist=allowlists.get(w.id),
                    cards_per_member=self._cards_per_member(),
                )
            ]
        )
        if not matching_workers:
            wanted = (
                f"hardware partitioning offering profile '{profile}'"
                if profile
                else "software slicing"
            )
            self._messages = [
                f"No node backing GPU Type '{label}' has {wanted} enabled "
                f"with capacity left."
            ]
            return []

        claims = await self._estimate_resource_claims(workers, matching_workers)
        if claims is None:
            return []
        self._vram_claim, self._ram_claim = claims
        matching_workers = self._filter_reserved_ram(matching_workers)

        if self._vram_claim <= self._member_vram_capacity():
            return [
                self._create_candidate(worker, detail, allowlists=allowlists)
                for worker in matching_workers
            ]

        if not self._model.distributed_inference_across_workers:
            self._messages = [
                f"The model requires approximately "
                f"{byte_to_gib(self._vram_claim)} GiB of VRAM, "
                f"but one slice of GPU Type '{label}' provides "
                f"{byte_to_gib(self._slice_vram)} GiB."
            ]
            return []

        slices_needed = math.ceil(self._vram_claim / self._slice_vram)
        if len(matching_workers) < slices_needed:
            self._messages = [
                f"The model requires approximately "
                f"{byte_to_gib(self._vram_claim)} GiB of VRAM, "
                f"needs {slices_needed} slices of GPU Type '{label}' "
                f"({byte_to_gib(self._slice_vram)} GiB each), "
                f"but only {len(matching_workers)} matching workers are available."
            ]
            return []

        ordered = sorted(matching_workers, key=lambda w: w.name)
        candidates = []
        for i, worker in enumerate(ordered):
            subordinates = (ordered[:i] + ordered[i + 1 :])[: slices_needed - 1]
            candidates.append(
                self._create_candidate(
                    worker, detail, subordinates, allowlists=allowlists
                )
            )
        return candidates

    async def _estimate_resource_claims(
        self, workers: List[Worker], matching_workers: List[Worker]
    ) -> Optional[Tuple[int, int]]:
        if is_gguf_model(self._model):
            return await self._estimate_gguf_resource_claims(matching_workers)
        vram_claim = await estimate_model_vram(
            self._model,
            self._config.huggingface_token,
            workers,
            backend_family=self._backend_family,
        )
        ram_claim = get_model_ram_claim(self._model)
        return vram_claim, ram_claim

    async def _estimate_gguf_resource_claims(
        self, workers: List[Worker]
    ) -> Optional[Tuple[int, int]]:
        """Estimate VRAM and host RAM for a GGUF model via gguf-parser.

        Explicit GPUSTACK_MODEL_VRAM_CLAIM / GPUSTACK_MODEL_RAM_CLAIM overrides
        take precedence. When both are declared, gguf-parser is skipped.
        """
        gpu_layers = _explicit_gguf_gpu_layers(self._model)
        if gpu_layers == 0 and not self._model.cpu_offloading:
            self._messages = [
                "The parameter --gpu-layers 0 requires CPU offloading. "
                "Please allow CPU offloading in the model configuration."
            ]
            return None

        env_vram_claim = get_vram_claim_from_model_env(self._model)
        env_ram_claim = get_ram_claim_from_model_env(self._model)
        if env_vram_claim is not None and env_ram_claim is not None:
            return env_vram_claim, env_ram_claim

        offload = GPUOffloadEnum.Full
        if gpu_layers == 0:
            offload = GPUOffloadEnum.Disable
        elif gpu_layers is not None:
            offload = GPUOffloadEnum.Partial

        try:
            claim = await calculate_gguf_model_resource_claim(
                self._model,
                offload=offload,
                workers=workers,
                cache_dir=self._config.cache_dir,
                backend_family=self._backend_family,
            )
        except Exception as e:
            if env_vram_claim is not None:
                fallback_ram = get_model_ram_claim(self._model)
                logger.warning(
                    "Failed to estimate GGUF resource claim for model %s (%s); "
                    "using declared GPUSTACK_MODEL_VRAM_CLAIM with fallback RAM claim %s",
                    self._model.name or self._model.readable_source,
                    e,
                    fallback_ram,
                )
                return env_vram_claim, fallback_ram
            logger.warning(
                "Failed to estimate GGUF resource claim for model %s: %s",
                self._model.name or self._model.readable_source,
                e,
            )
            self._messages = [
                f"Failed to estimate resource requirements for GGUF model: {e}"
            ]
            return None

        items = claim.resource_claim_estimate.items
        total_layers = items[-1].offloadLayers if items else None
        if (
            gpu_layers is not None
            and gpu_layers > 0
            and total_layers is not None
            and gpu_layers < total_layers
            and not self._model.cpu_offloading
        ):
            self._messages = [
                f"The parameter --gpu-layers {gpu_layers} requires CPU offloading. "
                "Please allow CPU offloading in the model configuration."
            ]
            return None

        selected_item = _select_gguf_estimate_item(items, gpu_layers)
        estimated_vram = (
            (selected_item.vrams[0].nonuma or selected_item.vrams[0].uma)
            if selected_item and selected_item.vrams
            else 0
        )
        estimated_ram = (
            (selected_item.ram.nonuma or selected_item.ram.uma)
            if selected_item and selected_item.ram
            else 0
        )

        if env_vram_claim is None and gpu_layers != 0 and estimated_vram <= 0:
            self._messages = [
                "Unable to determine VRAM requirements for the GGUF model. "
                "Ensure the model file is accessible or set GPUSTACK_MODEL_VRAM_CLAIM."
            ]
            return None

        vram_claim = env_vram_claim if env_vram_claim is not None else estimated_vram
        ram_claim = get_model_ram_claim(self._model, offloaded_ram=estimated_ram)
        return vram_claim, ram_claim

    async def _get_instance_type_detail(
        self, selector: GPUTypeSelector
    ) -> Optional[GPUInstanceTypeDetail]:
        """
        Read the local GPUInstanceType projection (synced by the operator
        controller); no Kubernetes reads in the scheduling path.
        """
        fields: dict = {
            "deleted_at": None,
            "name": selector.type,
        }
        # getattr: evaluation-time ModelSpec carries no cluster unless the
        # evaluation route stamped one; then fall back to an unscoped read.
        model_cluster_id = getattr(self._model, "cluster_id", None)
        if model_cluster_id is not None:
            fields["cluster_id"] = model_cluster_id
        async with async_session() as session:
            instance_types = await GPUInstanceType.all_by_fields(
                session,
                fields=fields,
            )
        matched = instance_types[0] if instance_types else None
        if matched is None or matched.status is None or matched.status.detail is None:
            return None
        return matched.status.detail

    def _filter_reserved_ram(self, workers: List[Worker]) -> List[Worker]:
        """Account for resource reservations before handing placement to Kubernetes."""
        available = [
            worker
            for worker in workers
            if not self._resource_view.has_reservation(worker.id)
            or self.get_worker_allocatable_resource(worker).ram >= self._ram_claim
        ]
        if not available:
            self._messages.append("Insufficient RAM after workload reservations.")
        return available

    def _get_card_vram(self, detail: GPUInstanceTypeDetail) -> int:
        if not detail.memory:
            return 0
        mib = parse_quantity_to_mib(detail.memory)
        return int(mib * _MIB) if mib else 0

    def _get_slice_vram(
        self,
        selector: GPUTypeSelector,
        detail: GPUInstanceTypeDetail,
        card_vram: int,
    ) -> int:
        if selector.accelerator_partitioned_profile:
            sliced_detail = detail.sliced_detail
            physical = sliced_detail.physical if sliced_detail else None
            for profile in (physical.profiles if physical else None) or []:
                if profile.name == selector.accelerator_partitioned_profile:
                    return int((profile.memory_mib or 0) * _MIB)
            return 0

        memory_percentage = selector.accelerator_sliced_memory_percentage or 0
        if memory_percentage == 0:
            # Whole-card exclusive mode.
            return card_vram
        return int(card_vram * memory_percentage / 100)

    def _worker_matches_pool(
        self, worker: Worker, detail: GPUInstanceTypeDetail
    ) -> bool:
        if not worker.status or not worker.status.gpu_devices:
            return False
        matching = sum(
            1
            for device in worker.status.gpu_devices
            if _device_matches_pool(device.vendor or "", device.name or "", detail)
        )
        # Counted, not merely found. What is free here is the node-side
        # scheduler's call (see `select_candidates`), but how many of the
        # pool's cards the node HAS is inventory, and a node with fewer than a
        # member needs cannot serve one however empty it is. Picking it anyway
        # produces a workload that sits Pending against a resource the node
        # never advertises enough of.
        return matching >= self._cards_per_member()

    async def _load_cluster_devices(self) -> Optional[dict]:
        """Every node's ``Devices`` in the model's cluster, keyed by node name.

        ``None`` — no cluster on the model (an evaluation that was never scoped
        to one), a cluster that has no such API, or a read that failed — means
        "cannot tell", and the caller keeps every pool worker rather than
        refusing to schedule on a transient cluster-API problem.
        """
        cluster_id = getattr(self._model, "cluster_id", None)
        if cluster_id is None:
            return None
        async with async_session() as session:
            cluster = await Cluster.one_by_id(session, cluster_id)
        if cluster is None or cluster.provider != ClusterProvider.Kubernetes:
            return None
        try:
            # Devices is cluster-scoped, so the owner identifier — which only
            # derives the org namespace of namespaced CRDs — never reaches the
            # wire; the constructor requires one regardless.
            async with ClusterOps(
                server_api_port=self._config.get_api_port(),
                cluster_id=cluster.id,
                cluster_registration_token=cluster.registration_token,
                cluster_owner_principal_identifier=PLATFORM_PRINCIPAL_NAME,
            ) as ops:
                result = await ops.list_devices()
        except Exception as e:
            logger.warning("Failed to read devices of cluster %s: %s", cluster_id, e)
            return None
        by_node = {}
        for item in result.get("items") or []:
            name = (item.get("metadata") or {}).get("name")
            if name:
                by_node[name] = item
        return by_node

    def _get_worker_gpu_type(
        self, worker: Worker, detail: GPUInstanceTypeDetail
    ) -> str:
        for device in worker.status.gpu_devices or []:
            if _device_matches_pool(device.vendor or "", device.name or "", detail):
                return device.type
        return ""

    def _get_worker_pool_gpu_indexes(
        self, worker: Worker, detail: GPUInstanceTypeDetail
    ) -> Optional[List[int]]:
        indexes: List[int] = []
        for device in (worker.status.gpu_devices if worker.status else None) or []:
            idx = getattr(device, "index", None)
            if idx is not None and _device_matches_pool(
                device.vendor or "", device.name or "", detail
            ):
                indexes.append(idx)
        return indexes or None

    def _operator_gpu_allowlists(
        self, workers: List[Worker], detail: GPUInstanceTypeDetail
    ) -> Dict[int, Dict[int, str]]:
        """Constrain the operator on nodes that have GPUs set aside."""
        allowlists = {}
        for worker in workers:
            excluded = self._resource_view.fully_reserved_gpu_indexes(worker)
            if not excluded:
                continue
            allowlists[worker.id] = {
                device.index: device.uuid or ""
                for device in worker.status.gpu_devices or []
                if device.index is not None
                and device.index >= 0
                and device.index not in excluded
                and _device_matches_pool(device.vendor or "", device.name or "", detail)
            }
        return allowlists

    def _create_slice_claim(self) -> ComputedResourceClaim:
        # The vram key is a placeholder card index: without card-level
        # selection the real index is only known after the device plugin
        # allocates, and is re-keyed on allocation read-back.
        return ComputedResourceClaim(
            vram={0: self._slice_vram},
            ram=self._ram_claim,
        )

    def _create_candidate(
        self,
        worker: Worker,
        detail: GPUInstanceTypeDetail,
        subordinate_workers: Optional[List[Worker]] = None,
        *,
        allowlists: Optional[Mapping[int, Dict[int, str]]] = None,
    ) -> ModelInstanceScheduleCandidate:
        gpu_type = self._get_worker_gpu_type(worker, detail)
        eligible_by_worker: Dict[int, List[int]] = {}

        def claim_for(member: Worker) -> ComputedResourceClaim:
            allowed = (allowlists or {}).get(member.id)
            indexes = (
                sorted(allowed)
                if allowed is not None
                else self._get_worker_pool_gpu_indexes(member, detail)
            )
            if indexes is not None:
                eligible_by_worker[member.id] = indexes
            claim = self._create_slice_claim()
            claim.operator_gpu_allowlist = allowed
            return claim

        subordinates = [
            ModelInstanceSubordinateWorker(
                worker_id=w.id,
                worker_name=w.name,
                worker_ip=w.ip,
                worker_ifname=w.ifname,
                total_gpus=len(w.status.gpu_devices or []),
                gpu_type=self._get_worker_gpu_type(w, detail),
                gpu_indexes=None,
                computed_resource_claim=claim_for(w),
            )
            for w in subordinate_workers or []
        ]
        return ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_indexes=None,
            gpu_type=gpu_type,
            computed_resource_claim=claim_for(worker),
            subordinate_workers=subordinates or None,
            estimated_vram_claim=getattr(self, "_vram_claim", None) or None,
            eligible_gpu_indexes_by_worker=eligible_by_worker or None,
        )
