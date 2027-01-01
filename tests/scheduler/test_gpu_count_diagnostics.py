from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from gpustack.policies.candidate_selectors import base_candidate_selector
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import scheduler
from gpustack.schemas.models import BackendEnum, GPUSelector
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.schemas.workers import (
    GPUDeviceConfig,
    GPUMaintenance,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.utils.gpu_config import gpu_primary_key
from tests.fixtures.workers.fixtures import (
    linux_nvidia_0_4090_24gx1,
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_3_4090_24gx1,
    linux_nvidia_4_4080_16gx4,
)
from tests.utils.model import new_model, new_model_instance


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [{}, {"gpu_devices": []}, None])
@pytest.mark.parametrize("spare_pin", [False, True])
async def test_sglang_manual_gpu_pool_reports_inventory_and_vram(
    config, monkeypatch, status, spare_pin
):
    worker_a = linux_nvidia_0_4090_24gx1()
    worker_b = linux_nvidia_1_4090_24gx1()
    worker_c = linux_nvidia_3_4090_24gx1(reserved=False)
    for name, worker in zip("ABC", (worker_a, worker_b, worker_c)):
        worker.name = name
        worker.state = WorkerStateEnum.READY
        worker.cluster_id = 1
    worker_b.status = (
        WorkerStatus.model_validate(status) if status is not None else None
    )
    pinned = ["A:cuda:0", "B:cuda:0"]
    if spare_pin:
        pinned.append("C:cuda:0")
    model = new_model(
        1,
        "sglang-manual-pool",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        cluster_id=1,
        backend=BackendEnum.SGLANG,
        image_name="gpustack/runner:cuda13.0-sglang0.5.23",
        backend_parameters=["--tp=1", "--pp-size=2", "--mem-fraction-static=0.5"],
        gpu_selector=GPUSelector(gpu_ids=pinned, gpus_per_replica=2),
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
    )
    instance = new_model_instance(1, "pending", model.id)
    monkeypatch.setattr(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        AsyncMock(
            return_value=SimpleNamespace(
                num_attention_heads=8, max_position_embeddings=32768
            )
        ),
    )
    monkeypatch.setattr(
        "gpustack.scheduler.port_budget.worker_port_snapshots",
        AsyncMock(
            return_value={
                worker.id: WorkerPortAvailability(
                    worker_id=worker.id, generation=uuid4(), port_range="40000-40063"
                )
                for worker in (worker_a, worker_c)
            }
        ),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)

    async def find_candidate(workers):
        return await scheduler.find_candidate(
            None,
            config,
            model,
            workers,
            [instance],
            exclude_instance_id=instance.id,
            resource_view=ResourceView([]),
        )

    candidate, messages = await find_candidate([worker_a, worker_b])
    diagnostic = "\n".join(messages)
    assert candidate is None
    assert "Matched 2 workers by gpu selector" in diagnostic
    assert "requires 2 GPUs per replica (TP=1, PP=2)" in diagnostic
    assert "provide only 1 eligible GPU in the selected pool" in diagnostic
    if status is None:
        assert (
            "Selected workers without reported status or GPU inventory: B."
            in diagnostic
        )
    else:
        assert "Selected workers reporting no GPUs: B." in diagnostic
    assert "The model requires approximately 2.0 GiB of VRAM" in diagnostic
    assert "--mem-fraction-static=0.5" in diagnostic

    model.gpu_selector.gpu_ids = ["A:cuda:0", "B:cuda:0", "C:cuda:0"]
    candidate, messages = await find_candidate([worker_a, worker_b, worker_c])
    assert candidate is not None, messages
    assert not candidate.overcommit
    assert {
        candidate.worker.name,
        *(w.worker_name for w in candidate.subordinate_workers),
    } == {
        "A",
        "C",
    }
    assert "GPUs per replica" not in "\n".join(messages)


@pytest.mark.asyncio
async def test_gpu_count_shortfall_uses_eligible_wording_after_maintenance_filter(
    config, monkeypatch
):
    worker = linux_nvidia_4_4080_16gx4()
    worker.state = WorkerStateEnum.READY
    worker.cluster_id = 1
    worker.gpu_device_configs = {
        gpu_primary_key(gpu): GPUDeviceConfig(
            uuid=gpu.uuid,
            type=gpu.type,
            index=gpu.index,
            maintenance=GPUMaintenance(enabled=True, message="maintenance"),
        )
        for gpu in worker.status.gpu_devices[:2]
    }
    model = new_model(
        1,
        "vllm-maintenance-shortfall",
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        cluster_id=1,
        backend=BackendEnum.VLLM,
        image_name="gpustack/runner:cuda12.8-vllm0.18.0",
        backend_parameters=["--tensor-parallel-size=4"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
    )
    instance = new_model_instance(1, "pending", model.id)
    monkeypatch.setattr(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        AsyncMock(
            return_value=SimpleNamespace(
                num_attention_heads=16, max_position_embeddings=32768
            )
        ),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)

    candidate, messages = await scheduler.find_candidate(
        None,
        config,
        model,
        [worker],
        [instance],
        exclude_instance_id=instance.id,
        resource_view=ResourceView([]),
    )
    diagnostic = "\n".join(messages)
    assert candidate is None
    assert "Excluded 2 GPUs in maintenance mode." in diagnostic
    assert "requires 4 GPUs per replica (TP=4)" in diagnostic
    assert "provide only 2 eligible GPUs" in diagnostic
    assert "report only" not in diagnostic
