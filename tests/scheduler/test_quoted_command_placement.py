"""Quoted command values stay opaque during GPU memory placement."""

from unittest.mock import AsyncMock

import pytest

from gpustack.policies.candidate_selectors import (
    vllm_omni_resource_fit_selector as omni,
)
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import scheduler
from gpustack.schemas.models import BackendEnum, CategoryEnum
from tests.fixtures.workers.fixtures import linux_nvidia_1_4090_24gx1
from tests.utils.model import new_model


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [BackendEnum.CUSTOM, BackendEnum.VLLM])
@pytest.mark.parametrize(
    "command,parameters,fraction",
    [
        ("""serve --chat-template="it's" --gpu-memory-utilization 0.7""", [], 0.7),
        (
            'serve --gpu-memory-utilization=0.45 --chat-template="x --mem-fraction-static 0.9"',
            [],
            0.45,
        ),
        (
            "serve --gpu-memory-utilization 0.8",
            ["--dtype auto --gpu-memory-utilization 0.6"],
            0.6,
        ),
    ],
)
async def test_quoted_command_memory_claim(
    config, monkeypatch, backend, command, parameters, fraction
):
    if backend == BackendEnum.VLLM:
        parameters = ["--omni", *parameters]
    model = new_model(
        1,
        "example",
        huggingface_repo_id="test/example",
        categories=[CategoryEnum.IMAGE],
        backend=backend,
        run_command=command,
        backend_parameters=parameters,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 * 1024**3)},
    )
    worker = linux_nvidia_1_4090_24gx1()
    monkeypatch.setattr(
        scheduler.WorkerFilterChain, "filter", AsyncMock(return_value=([worker], []))
    )
    monkeypatch.setattr(
        omni, "get_pretrained_config_with_workers", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        omni, "get_diffusers_model_index_with_workers", AsyncMock(return_value=None)
    )

    # Omni inherits the fraction reader but computes its claim from its own stage plan.
    view = ResourceView([])
    selector = scheduler.build_candidate_selector(config, model, [], resource_view=view)
    assert isinstance(selector, omni.VLLMOmniResourceFitSelector) == (
        backend == BackendEnum.VLLM
    )
    assert selector._whole_card_fraction == fraction

    candidate, messages = await scheduler.find_candidate(
        object(),
        config,
        model,
        [worker],
        [],
        resource_view=view,
        families_by_owner={},
        backend_families={},
        release_read_tx=False,
    )
    assert candidate is not None, messages
    total = worker.status.gpu_devices[0].memory.total
    assert candidate.computed_resource_claim.vram == {0: int(total * fraction)}
