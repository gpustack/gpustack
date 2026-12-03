"""Physical card ownership and capacity for Docker model runners."""

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.schemas.models import (
    ComputedResourceClaim,
    DockerGPUSliceClaim,
    member_worker_ids,
)
from gpustack.utils.gpu import make_gpu_id
from gpustack.utils.model_instance_workers import (
    model_instance_requires_docker_gpu_stop,
)
from gpustack.validation.docker_slice import slice_policy


def devices(worker):
    return getattr(getattr(worker, "status", None), "gpu_devices", None) or []


def supports_slice(worker, gpu):
    reserved = worker.system_reserved
    ram = worker.status.memory if worker.status else None
    return bool(
        worker.system_principal_id
        and getattr(worker.status, "docker_daemon_id", None)
        and reserved
        and reserved.vram is not None
        and reserved.ram is not None
        and ram
        and ram.total
        and gpu.docker_slice_supported
        and gpu.type == "cuda"
        and (gpu.uuid or "").startswith("GPU-")
        and gpu.memory
        and gpu.memory.total
    )


def slice_claim(instance):
    return getattr(
        getattr(instance, "computed_resource_claim", None), "docker_slice", None
    )


def matches_slice_device(model, worker, gpu):
    policy = slice_policy(model)
    if not policy:
        return False
    ids = model.gpu_selector.gpu_ids or []
    if len(ids) != 1 or gpu.type != "cuda":
        return False
    uuid = policy.gpu_uuid
    if uuid:
        return ids[0].rsplit(":", 2)[:2] == [worker.name, "cuda"] and gpu.uuid == uuid
    return make_gpu_id(worker.name, gpu.type, gpu.index) == ids[0]


def _holds_whole_card(binding, worker, gpu, instance):
    if not binding.gpu_indexes:
        return False
    if (getattr(binding, "gpu_type", None) or instance.gpu_type) not in (None, "cuda"):
        return False
    claim = binding.computed_resource_claim
    if getattr(claim, "docker_slice", None):
        return False
    uuids = getattr(claim, "docker_gpu_uuids", None)
    if uuids:
        return gpu.uuid in uuids.values()
    if binding.worker_id != worker.id:
        return False
    if getattr(instance.computed_resource_claim, "docker_slice_exclusive", False):
        # Historical exclusive bindings have no physical ID. Release them
        # through the Worker stop barrier before admitting any shared card.
        return True
    return gpu.index in binding.gpu_indexes


def allocations_on_gpu(instances, worker, gpu):
    """Include retiring instances until their actual binding disappears."""
    whole = False
    memory = compute = 0
    for instance in instances:
        claim = slice_claim(instance)
        if claim and claim.gpu_uuid == gpu.uuid:
            memory += claim.memory_bytes
            compute += claim.compute_percent
            continue
        assignments = [instance]
        distributed = getattr(instance, "distributed_servers", None)
        assignments.extend(getattr(distributed, "subordinate_workers", None) or [])
        if any(_holds_whole_card(a, worker, gpu, instance) for a in assignments):
            whole = True
    return whole, memory, compute


def whole_gpu_available(instances, guarded, worker, gpu):
    # On opted-in cards even an ordinary binding requires the whole card.
    # Elsewhere ordinary deployments can pack together, until a previous
    # protected allocation on this physical GPU has actually stopped.
    holders = instances if getattr(gpu, "docker_slice_supported", False) else guarded
    whole, memory, _ = allocations_on_gpu(holders, worker, gpu)
    return not (whole or memory)


def unresolved_gpu_conflicts(guarded, worker_ids, daemon_ids):
    return any(
        worker_ids.intersection(member_worker_ids(row))
        or daemon_ids.intersection(
            (row.computed_resource_claim.docker_daemon_ids or {}).values()
        )
        for row in guarded
    )


def available_for_whole_models(workers, instances):
    guarded = [row for row in instances if model_instance_requires_docker_gpu_stop(row)]
    result = []
    for worker in workers:
        inventory = devices(worker)
        opted_in = any(
            getattr(gpu, "docker_slice_supported", False) for gpu in inventory
        )
        if not guarded and not opted_in:
            result.append(worker)
            continue
        allowed = []
        for gpu in inventory:
            if getattr(gpu, "type", None) == "cuda":
                if getattr(gpu, "uuid", None):
                    if not whole_gpu_available(instances, guarded, worker, gpu):
                        continue
                elif opted_in or unresolved_gpu_conflicts(
                    guarded,
                    {worker.id},
                    {getattr(worker.status, "docker_daemon_id", None)},
                ):
                    continue
            allowed.append(gpu)
        if len(allowed) == len(inventory):
            result.append(worker)
        else:
            status = worker.status.model_copy(update={"gpu_devices": allowed})
            result.append(worker.model_copy(update={"status": status}))
    return result


class DockerGPUFilter:
    def __init__(self, model, instances, cpu_only):
        self.model = model
        self.instances = instances
        self.cpu_only = cpu_only

    async def filter(self, workers):
        if self.cpu_only:
            return workers, []
        if not slice_policy(self.model):
            return available_for_whole_models(workers, self.instances), []
        workers = [worker for worker in workers if worker.deleted_at is None]
        selected = {
            gpu.uuid
            for worker in workers
            if worker.cluster_id == self.model.cluster_id
            for gpu in devices(worker)
            if gpu.uuid and matches_slice_device(self.model, worker, gpu)
        }
        if any(
            sum(any(gpu.uuid == uuid for gpu in devices(w)) for w in workers) > 1
            for uuid in selected
        ):
            return [], ["The same physical GPU is reported by multiple Workers."]
        return workers, []


def slice_candidate(model, workers, instances, resources, required_vram, required_ram):
    policy = slice_policy(model)
    for worker in workers:
        for gpu in devices(worker):
            if not matches_slice_device(model, worker, gpu):
                continue
            if not supports_slice(worker, gpu):
                return (
                    None,
                    "The selected Worker has not enabled this physical CUDA GPU for slicing.",
                )
            whole, used_bytes, used_compute = allocations_on_gpu(instances, worker, gpu)
            available = resources.allocatable(worker, "cuda")
            memory = policy.memory_limit_bytes(gpu.memory.total)
            if whole:
                return None, "A whole-card workload is still bound to the selected GPU."
            if (
                not memory
                or memory > available.vram.get(gpu.index, 0)
                or memory + used_bytes > gpu.memory.total - worker.system_reserved.vram
                or used_compute + policy.compute_percent > 100
                or required_ram > available.ram
            ):
                return (
                    None,
                    "Insufficient unreserved GPU memory, GPU compute or Worker RAM.",
                )
            if required_vram * 10 > memory * 9:
                return (
                    None,
                    "The estimated model memory exceeds vLLM's 90% budget inside this slice.",
                )
            claim = DockerGPUSliceClaim(
                gpu_uuid=gpu.uuid,
                memory_bytes=memory,
                compute_percent=policy.compute_percent,
            )
            return (
                ModelInstanceScheduleCandidate(
                    worker=worker,
                    gpu_type="cuda",
                    gpu_indexes=[gpu.index],
                    computed_resource_claim=ComputedResourceClaim(
                        vram={gpu.index: memory}, ram=required_ram, docker_slice=claim
                    ),
                ),
                "",
            )
    return None, "The selected Docker GPU is unavailable."
