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


def _whole_binding_keys(binding, instance):
    if not binding.gpu_indexes or (
        getattr(binding, "gpu_type", None) or instance.gpu_type
    ) not in (None, "cuda"):
        return
    claim = binding.computed_resource_claim
    if getattr(claim, "docker_slice", None):
        return
    uuids = getattr(claim, "docker_gpu_uuids", None)
    if uuids:
        yield from uuids.values()
    elif getattr(instance.computed_resource_claim, "docker_slice_exclusive", False):
        # An old exclusive allocation without UUIDs holds every card on its Worker.
        yield (binding.worker_id, None)
    else:
        for index in binding.gpu_indexes:
            yield (binding.worker_id, index)


def _instance_whole_binding_keys(instance):
    yield from _whole_binding_keys(instance, instance)
    distributed = getattr(instance, "distributed_servers", None)
    for member in getattr(distributed, "subordinate_workers", None) or ():
        yield from _whole_binding_keys(member, instance)


def _card_keys(worker, gpu):
    return (gpu.uuid, (worker.id, gpu.index), (worker.id, None))


def allocations_on_gpu(instances, worker, gpu):
    """Include retiring instances until their actual binding disappears."""
    whole = False
    memory = compute = 0
    keys = set(_card_keys(worker, gpu))
    for instance in instances:
        claim = slice_claim(instance)
        if claim and claim.gpu_uuid == gpu.uuid:
            memory += claim.memory_bytes
            compute += claim.compute_percent
            continue
        if not whole and not keys.isdisjoint(_instance_whole_binding_keys(instance)):
            whole = True
    return whole, memory, compute


class WholeGPUClaims:
    """Index one scheduling snapshot by physical UUID or legacy Worker/index binding."""

    def __init__(self, instances, *, include_ordinary):
        self._ordinary = set()
        self._guarded = set()
        self._guarded_workers = set()
        self._guarded_daemons = set()
        for row in instances:
            if model_instance_requires_docker_gpu_stop(row):
                self._guarded_workers.update(member_worker_ids(row))
                self._guarded_daemons.update(
                    (row.computed_resource_claim.docker_daemon_ids or {}).values()
                )
                lease = slice_claim(row)
                if lease:
                    self._guarded.add(lease.gpu_uuid)
                self._guarded.update(_instance_whole_binding_keys(row))
            elif include_ordinary:
                self._ordinary.update(_instance_whole_binding_keys(row))

    def __bool__(self):
        return bool(
            self._ordinary
            or self._guarded
            or self._guarded_workers
            or self._guarded_daemons
        )

    def available(self, worker, gpu):
        # Ordinary deployments may pack together only on cards without opt-in.
        keys = _card_keys(worker, gpu)
        return self._guarded.isdisjoint(keys) and (
            not getattr(gpu, "docker_slice_supported", False)
            or self._ordinary.isdisjoint(keys)
        )

    def unresolved_conflicts(self, worker_ids, daemon_ids):
        return not self._guarded_workers.isdisjoint(
            worker_ids
        ) or not self._guarded_daemons.isdisjoint(daemon_ids)


def available_for_whole_models(workers, instances):
    opted_in_workers = {
        worker.id
        for worker in workers
        if any(getattr(gpu, "docker_slice_supported", False) for gpu in devices(worker))
    }
    claims = WholeGPUClaims(instances, include_ordinary=bool(opted_in_workers))
    if not opted_in_workers and not claims:
        return workers
    result = []
    for worker in workers:
        inventory = devices(worker)
        unknown_blocked = worker.id in opted_in_workers or claims.unresolved_conflicts(
            (worker.id,),
            (getattr(getattr(worker, "status", None), "docker_daemon_id", None),),
        )
        allowed = []
        for gpu in inventory:
            if getattr(gpu, "type", None) == "cuda":
                if getattr(gpu, "uuid", None):
                    if not claims.available(worker, gpu):
                        continue
                elif unknown_blocked:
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
