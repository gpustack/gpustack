from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from gpustack.policies.resource_view import ResourceView
import pytest

from gpustack.policies.base import Allocatable, ModelInstanceScheduleCandidate
from gpustack.policies.scorers.placement_scorer import PlacementScorer, ScaleTypeEnum
from gpustack.schemas.models import (
    ComputedResourceClaim,
    ModelInstanceSubordinateWorker,
    PlacementStrategyEnum,
)
from tests.utils.model import new_model


@pytest.mark.asyncio
async def test_binpack_scale_down_single_gpu_handles_none_ram_claim():
    model = new_model(
        1,
        "m",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        placement_strategy=PlacementStrategyEnum.BINPACK,
    )
    scorer = PlacementScorer(model, [], resource_view=ResourceView([]))

    score = await scorer._score_binpack_item(
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(
            ram=None,
            vram={0: 10 * 1024**3},
        ),
        allocatable=Allocatable(
            ram=40 * 1024**3,
            vram={0: 24 * 1024**3},
        ),
        scale_type=ScaleTypeEnum.SCALE_DOWN,
    )

    assert score is not None
    assert score > 0


@pytest.mark.asyncio
async def test_binpack_scale_down_single_gpu_handles_none_vram_claim():
    model = new_model(
        2,
        "m2",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        placement_strategy=PlacementStrategyEnum.BINPACK,
    )
    scorer = PlacementScorer(model, [], resource_view=ResourceView([]))

    score = await scorer._score_binpack_item(
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(
            ram=10 * 1024**3,
            vram=None,
        ),
        allocatable=Allocatable(
            ram=40 * 1024**3,
            vram={0: 24 * 1024**3},
        ),
        scale_type=ScaleTypeEnum.SCALE_DOWN,
    )

    assert score is not None
    assert score > 0


def _gib(n):
    return n * 1024**3


def _distributed_candidate(main_used_gib, subordinate_ids, subordinate_used_gib):
    """A candidate whose every card is `*_used_gib` out of 100 GiB allocatable."""
    return ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1),
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(
            ram=0, vram={0: _gib(main_used_gib)}
        ),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=worker_id,
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(
                    ram=0, vram={0: _gib(subordinate_used_gib)}
                ),
            )
            for worker_id in subordinate_ids
        ],
    )


@pytest.mark.asyncio
async def test_binpack_weighs_subordinate_workers_by_their_mean_score():
    """The score of a distributed candidate is the weighted mean of its main
    worker and each subordinate worker, so it stays within the max score and
    does not grow with the number of subordinate workers."""
    model = new_model(
        3,
        "m3",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        placement_strategy=PlacementStrategyEnum.BINPACK,
    )
    resource_view = MagicMock()
    resource_view.allocatable.return_value = Allocatable(
        ram=_gib(100), vram={0: _gib(100)}
    )
    scorer = PlacementScorer(model, [], resource_view=resource_view, max_score=100)

    tight = _distributed_candidate(80, [2], 80)
    loose = _distributed_candidate(60, [2, 3, 4], 60)

    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    workers = [SimpleNamespace(id=i) for i in range(1, 5)]
    with (
        patch(
            "gpustack.policies.scorers.placement_scorer.async_session",
            return_value=session,
        ),
        patch(
            "gpustack.policies.scorers.placement_scorer.Worker.all_by_ids",
            AsyncMock(return_value=workers),
        ),
    ):
        await scorer.score_binpack([tight, loose])

    # Every card of `tight` is 80% used and every card of `loose` 60%.
    assert tight.score == pytest.approx(80 * 2 / 3)
    assert loose.score == pytest.approx(60 * 2 / 3)
    assert tight.score > loose.score
