from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

from gpustack.policies.resource_view import ResourceView
import pytest

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.policies.scorers.placement_scorer import PlacementScorer, ScaleTypeEnum
from gpustack.schemas.models import ComputedResourceClaim, PlacementStrategyEnum
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_2_4080_16gx2,
)
from tests.utils.model import new_model, new_model_instance


def make_candidate(worker, gpu_indexes):
    vram = {gpu_indexes[0]: 1} if gpu_indexes else None
    claim = ComputedResourceClaim(ram=1, vram=vram)
    return ModelInstanceScheduleCandidate(
        worker=worker,
        gpu_indexes=gpu_indexes,
        computed_resource_claim=claim,
    )


@pytest.mark.asyncio
async def test_spread_prefers_worker_with_zero_current_instances():
    w1 = linux_nvidia_1_4090_24gx1()
    w2 = linux_nvidia_2_4080_16gx2()

    model = new_model(
        1,
        "m",
        placement_strategy=PlacementStrategyEnum.SPREAD,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
    )
    # One current model instance already on w2
    mis = [new_model_instance(1, "mi1", model.id, worker_id=w2.id, gpu_indexes=[0])]

    scorer = PlacementScorer(model, mis, resource_view=ResourceView(mis))
    candidates = [make_candidate(w1, [0]), make_candidate(w2, [0])]
    scored = await scorer.score(candidates)

    assert scored[0].score > scored[1].score


@pytest.mark.asyncio
async def test_spread_prefers_worker_with_fewer_current_instances_when_all_have_current():
    w1 = linux_nvidia_1_4090_24gx1()
    w2 = linux_nvidia_2_4080_16gx2()

    model = new_model(
        2,
        "m2",
        placement_strategy=PlacementStrategyEnum.SPREAD,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
    )
    mis = [
        new_model_instance(1, "mi1", model.id, worker_id=w1.id, gpu_indexes=[0]),
        new_model_instance(2, "mi2", model.id, worker_id=w2.id, gpu_indexes=[0]),
        new_model_instance(3, "mi3", model.id, worker_id=w2.id, gpu_indexes=[1]),
    ]

    scorer = PlacementScorer(model, mis, resource_view=ResourceView(mis))
    candidates = [make_candidate(w1, [0]), make_candidate(w2, [0])]
    scored = await scorer.score(candidates)

    assert scored[0].score > scored[1].score


@pytest.mark.asyncio
async def test_spread_considers_other_model_instances_as_secondary_weight():
    w1 = linux_nvidia_1_4090_24gx1()
    w2 = linux_nvidia_2_4080_16gx2()

    model = new_model(
        3,
        "m3",
        placement_strategy=PlacementStrategyEnum.SPREAD,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
    )
    other_model_id = 999

    mis = [
        new_model_instance(1, "mi1", model.id, worker_id=w1.id, gpu_indexes=[0]),
        new_model_instance(2, "mi2", model.id, worker_id=w2.id, gpu_indexes=[0]),
        new_model_instance(
            3,
            "mi_other1",
            other_model_id,
            worker_id=w2.id,
            gpu_indexes=[1],
        ),
        new_model_instance(
            4,
            "mi_other2",
            other_model_id,
            worker_id=w2.id,
            gpu_indexes=[1],
        ),
    ]

    scorer = PlacementScorer(model, mis, resource_view=ResourceView(mis))
    candidates = [make_candidate(w1, [0]), make_candidate(w2, [0])]
    scored = await scorer.score(candidates)

    assert scored[0].score > scored[1].score


@pytest.mark.asyncio
async def test_spread_prefers_gpu_with_fewer_instances_on_same_worker():
    w1 = linux_nvidia_2_4080_16gx2()

    model = new_model(
        4,
        "m4",
        placement_strategy=PlacementStrategyEnum.SPREAD,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
    )
    mis = [
        new_model_instance(1, "mi1", model.id, worker_id=w1.id, gpu_indexes=[0]),
        new_model_instance(2, "mi2", model.id, worker_id=w1.id, gpu_indexes=[0]),
    ]

    scorer = PlacementScorer(model, mis, resource_view=ResourceView(mis))
    candidates = [make_candidate(w1, [0]), make_candidate(w1, [1])]
    scored = await scorer.score(candidates)

    assert scored[1].score > scored[0].score


@pytest.mark.asyncio
async def test_spread_scale_down_scopes_stats_to_hosting_workers():
    """SPREAD scale-down scores instances using only workers hosting the scored
    instances, so a worker with more replicas of the current model scores lower
    (preferred for scale-down) than a worker with fewer current replicas even
    when the latter hosts more instances of other models."""
    w1 = linux_nvidia_1_4090_24gx1()
    w2 = linux_nvidia_2_4080_16gx2()

    model = new_model(
        5,
        "m5",
        placement_strategy=PlacementStrategyEnum.SPREAD,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
    )
    other_model_id = 999
    mi_w1 = new_model_instance(1, "mi1", model.id, worker_id=w1.id, gpu_indexes=[0])
    mi_w2_a = new_model_instance(2, "mi2", model.id, worker_id=w2.id, gpu_indexes=[0])
    mi_w2_b = new_model_instance(3, "mi3", model.id, worker_id=w2.id, gpu_indexes=[1])
    other_mis = [
        new_model_instance(
            10 + idx, f"other-{idx}", other_model_id, worker_id=w1.id, gpu_indexes=[0]
        )
        for idx in range(4)
    ]
    all_mis = [mi_w1, mi_w2_a, mi_w2_b, *other_mis]

    @asynccontextmanager
    async def _fake_session():
        yield object()

    scorer = PlacementScorer(
        model,
        all_mis,
        scale_type=ScaleTypeEnum.SCALE_DOWN,
        resource_view=ResourceView(all_mis),
    )
    with (
        patch(
            "gpustack.policies.scorers.placement_scorer.async_session",
            _fake_session,
        ),
        patch(
            "gpustack.policies.scorers.placement_scorer.Worker.all_by_ids",
            AsyncMock(return_value=[w1, w2]),
        ) as mock_all_by_ids,
    ):
        scored = await scorer.score_instances([mi_w1, mi_w2_a, mi_w2_b])

    mock_all_by_ids.assert_awaited_once()
    by_id = {item.model_instance.id: item.score for item in scored}
    assert by_id[mi_w2_a.id] < by_id[mi_w1.id]
    assert by_id[mi_w2_b.id] < by_id[mi_w1.id]
