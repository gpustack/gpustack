from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from gpustack.policies.docker_slice import (
    DockerGPUFilter,
    available_for_whole_models,
    matches_slice_device,
    slice_candidate,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.schemas.gpu_devices import GPUDevice
from gpustack.schemas.models import ComputedResourceClaim, GPUSelector, ModelCreate
from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus
from gpustack.validation.docker_slice import validate_docker_slice_spec

MIB = 1024**2


def deployment(**kwargs):
    settings = dict(
        name="tiny",
        source="local_path",
        local_path="/models/tiny",
        backend="vLLM",
        cluster_id=1,
        replicas=2,
        gpu_selector={
            "gpu_ids": ["test:cuda:0"],
            "docker_slice": {"memory_percent": 25, "compute_percent": 50},
        },
    )
    return ModelCreate.model_validate({**settings, **kwargs})


def host():
    return Worker(
        id=1,
        name="test",
        cluster_id=1,
        system_principal_id=9,
        system_reserved=SimpleNamespace(vram=0, ram=0),
        status=WorkerStatus.model_validate(
            {
                "docker_daemon_id": "test-daemon",
                "memory": {"total": 64000 * MIB},
                "gpu_devices": [
                    {
                        "name": "RTX 4090",
                        "type": "cuda",
                        "index": 0,
                        "uuid": "GPU-unit-test",
                        "docker_slice_supported": True,
                        "memory": {"total": 49140 * MIB},
                    }
                ],
            }
        ),
    )


def binding(claim=None):
    return SimpleNamespace(
        worker_id=1,
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=claim,
        distributed_servers=None,
    )


def choose(model, worker, rows, size=100 * MIB):
    return slice_candidate(model, [worker], rows, ResourceView(rows), size, 0)[0]


def test_replica_ownership_and_release():
    model, worker = deployment(), host()
    first = choose(model, worker, [])
    assert first.computed_resource_claim.vram == {0: 12285 * MIB}
    rows = [binding(first.computed_resource_claim)]
    rows[0].draining_since = "awaiting acknowledgement"
    second = choose(model, worker, rows)
    assert second
    rows.append(binding(second.computed_resource_claim))
    assert choose(model, worker, rows) is None
    assert not available_for_whole_models([worker], rows)[0].status.gpu_devices
    assert len(worker.status.gpu_devices) == 1
    rows.pop(0)
    assert choose(model, worker, rows)
    assert not available_for_whole_models([worker], rows)[0].status.gpu_devices
    rows.clear()
    assert available_for_whole_models([worker], rows)[0].status.gpu_devices


def test_whole_or_subordinate_binding_blocks_slicing():
    model, worker = deployment(), host()
    whole = binding(ComputedResourceClaim(vram={0: 1}))
    assert choose(model, worker, [whole]) is None
    distributed = binding()
    distributed.worker_id = 3
    distributed.distributed_servers = SimpleNamespace(subordinate_workers=[whole])
    assert choose(model, worker, [distributed]) is None


@pytest.mark.parametrize("selector", [None, {"gpu_ids": ["test:cuda:0"]}])
def test_model_without_slice_policy_cannot_match_a_slice_device(selector):
    worker = host()
    assert not matches_slice_device(
        deployment(gpu_selector=selector), worker, worker.status.gpu_devices[0]
    )


@pytest.mark.parametrize("on_subordinate", [False, True])
def test_renumbered_whole_gpu_blocks_its_physical_card(on_subordinate):
    model, worker = deployment(), host()
    card_a = worker.status.gpu_devices[0]
    card_b = card_a.model_copy(update={"uuid": "GPU-B", "index": 0})
    card_a.index = 1
    worker.status.gpu_devices = [card_b, card_a]
    whole = binding(
        ComputedResourceClaim(
            vram={0: 49140 * MIB},
            docker_slice_exclusive=True,
            docker_gpu_uuids={0: card_a.uuid},
        )
    )
    rows = [whole]
    if on_subordinate:
        primary = binding()
        primary.worker_id = 2
        primary.distributed_servers = SimpleNamespace(subordinate_workers=[whole])
        rows = [primary]
    model.gpu_selector.gpu_ids = ["test:cuda:1"]
    assert choose(model, worker, rows) is None
    model.gpu_selector.gpu_ids = ["test:cuda:0"]
    assert choose(model, worker, rows) is not None


@pytest.mark.parametrize("on_subordinate", [False, True])
def test_whole_filter_keeps_ordinary_gpu_sharing_but_retains_old_exclusive_claim(
    on_subordinate,
):
    worker = host()
    card = worker.status.gpu_devices[0]
    card.docker_slice_supported = False
    ordinary = card.model_copy(update={"uuid": "GPU-ordinary", "index": 1})
    worker.status.gpu_devices = [card, ordinary]
    binding_with_uuid = binding(ComputedResourceClaim(docker_gpu_uuids={0: card.uuid}))
    binding_with_uuid.worker_id = 99  # The card moved to the current Worker.
    if on_subordinate:
        protected = binding(ComputedResourceClaim(docker_slice_exclusive=True))
        protected.worker_id = 98
        protected.distributed_servers = SimpleNamespace(
            subordinate_workers=[binding_with_uuid]
        )
    else:
        protected = binding_with_uuid
        protected.computed_resource_claim.docker_slice_exclusive = True
    shared = binding(ComputedResourceClaim(vram={1: MIB}))
    shared.gpu_indexes = [1]
    [filtered] = available_for_whole_models([worker], [shared, protected])
    assert [g.index for g in filtered.status.gpu_devices] == [1]
    assert available_for_whole_models([worker], [shared])[0] is worker


@pytest.mark.asyncio
async def test_missing_gpu_uuid_is_fenced_per_worker_and_engine_but_cpu_is_unaffected():
    worker = host()
    card = worker.status.gpu_devices[0]
    card.docker_slice_supported = False
    card.uuid = None
    old = binding(
        ComputedResourceClaim(
            docker_slice_exclusive=True, docker_daemon_ids={99: "old-engine"}
        )
    )
    old.worker_id = 99
    assert available_for_whole_models([worker], [old])[0] is worker
    worker.status.docker_daemon_id = "old-engine"
    assert available_for_whole_models([worker], [old])[0].status.gpu_devices == []
    original, _ = await DockerGPUFilter(
        deployment(gpu_selector=None), [old], True
    ).filter([worker])
    assert original[0] is worker and original[0].status.gpu_devices == [card]


def test_slice_policy_follows_uuid_when_the_host_renumbers_devices():
    model, worker = deployment(), host()
    card_a = worker.status.gpu_devices[0]
    model.gpu_selector.docker_slice = model.gpu_selector.docker_slice.model_copy(
        update={"gpu_uuid": card_a.uuid}
    )
    card_a.index = 1
    worker.status.gpu_devices = [
        card_a.model_copy(update={"index": 0, "uuid": "GPU-B"}),
        card_a,
    ]
    candidate = choose(model, worker, [])
    assert candidate.gpu_indexes == [1]
    assert candidate.computed_resource_claim.docker_slice.gpu_uuid == card_a.uuid
    worker.status.gpu_devices = worker.status.gpu_devices[:1]
    assert choose(model, worker, []) is None


def test_whole_claim_holds_physical_gpu_across_worker_reregistration():
    model, worker = deployment(), host()
    whole = binding(
        ComputedResourceClaim(
            vram={0: MIB},
            docker_slice_exclusive=True,
            docker_gpu_uuids={0: worker.status.gpu_devices[0].uuid},
        )
    )
    whole.worker_id = 999
    assert choose(model, worker, [whole]) is None


def test_memory_limit_and_worker_capability():
    model, worker = deployment(), host()
    assert choose(model, worker, [], size=12000 * MIB) is None
    worker.status.gpu_devices[0].docker_slice_supported = False
    assert choose(model, worker, []) is None
    assert "docker_slice_supported" not in GPUDevice.__table__.columns
    assert not GPUDeviceStatus.model_construct().docker_slice_supported


@pytest.mark.parametrize("known_uuid", [True, False])
def test_whole_filter_reads_claims_independently_of_gpu_count(known_uuid):
    class CountedBinding:
        worker_id = 99
        gpu_type = "cuda"
        gpu_indexes = [0]
        distributed_servers = None
        reads = 0
        claim = ComputedResourceClaim(
            docker_slice_exclusive=True, docker_daemon_ids={99: "other-engine"}
        )

        @property
        def computed_resource_claim(self):
            self.reads += 1
            return self.claim

    def filter_cards(count):
        current = host()
        template = current.status.gpu_devices[0]
        current.status.gpu_devices = [
            template.model_copy(
                update={
                    "index": i,
                    "uuid": f"GPU-{i}" if known_uuid else None,
                    "docker_slice_supported": known_uuid,
                }
            )
            for i in range(count)
        ]
        other = CountedBinding()
        assert available_for_whole_models([current], [other])[0] is current
        return other.reads

    assert filter_cards(64) == filter_cards(1)


@pytest.mark.parametrize("bad", [0, 101, 1.5, True, "50"])
def test_strict_slice_schema(bad):
    with pytest.raises(ValidationError):
        GPUSelector(docker_slice={"memory_percent": bad, "compute_percent": 50})


def test_old_json_and_roundtrip():
    assert GPUSelector(gpu_ids=["test:cuda:0"]).model_dump() == {
        "gpu_ids": ["test:cuda:0"],
        "gpus_per_replica": None,
    }
    assert "docker_slice" not in ComputedResourceClaim().model_dump()
    model = deployment()
    validate_docker_slice_spec(model)
    assert (
        ModelCreate.model_validate(model.model_dump()).gpu_selector
        == model.gpu_selector
    )


@pytest.mark.parametrize(
    "change",
    [
        {"backend": "SGLang"},
        {"image_name": "replacement"},
        {"run_command": "run"},
        {"backend_parameters": ["--tensor_parallel_size=2"]},
        {"backend_parameters": ["--kv-cache-memory-bytes 123"]},
        {"env": {"LD_PRELOAD": "other-library"}},
        {"env": {"CUDA_DEVICE_MEMORY_LIMIT_0": "500m"}},
    ],
)
def test_slice_refuses_incompatible_configuration(change):
    with pytest.raises(ValueError):
        validate_docker_slice_spec(deployment(**change))
