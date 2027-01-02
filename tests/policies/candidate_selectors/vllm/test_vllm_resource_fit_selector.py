from gpustack.policies.resource_view import ResourceView
import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from transformers import AutoConfig, PretrainedConfig

from tests.utils.mock import mock_async_session

from gpustack.policies.utils import (
    get_model_num_attention_heads,
    get_model_vision_num_attention_heads,
)
from tests.utils.model import make_model, new_model, new_model_instance
from gpustack.policies.candidate_selectors import VLLMResourceFitSelector
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    ModelParameters,
)
from gpustack.policies.scorers.placement_scorer import PlacementScorer
from gpustack.scheduler import scheduler
from gpustack.scheduler.offer_slot import count_offer_slots
from gpustack.schemas.models import (
    CategoryEnum,
    ComputedResourceClaim,
    DistributedServers,
    ExtendedKVCacheConfig,
    KVCacheModeEnum,
    LoraListEntry,
    ModelConfigSnapshot,
    ModelInstanceLaunchIdentity,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    BackendEnum,
    RoleSpec,
    SourceEnum,
    member_worker_ids,
)
from gpustack.schemas.workers import WorkerStatus
from tests.fixtures.workers.fixtures import (
    linux_nvidia_19_4090_24gx2,
    linux_mix_1_nvidia_4080_16gx1_rocm_7800_16gx1,
    linux_nvidia_0_4090_24gx1,
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_22_H100_80gx8,
    linux_nvidia_23_H100_80gx8,
    linux_nvidia_24_H100_80gx8,
    linux_nvidia_25_H100_80gx8,
    linux_nvidia_3_4090_24gx1,
    linux_nvidia_4_4080_16gx4,
    linux_nvidia_5_a100_80gx2,
    linux_nvidia_6_a100_80gx2,
    linux_nvidia_7_a100_80gx2,
    linux_nvidia_2_4080_16gx2,
    linux_ascend_1_910b_64gx8,
    linux_rocm_1_7800_16gx1,
    linux_rocm_2_7800_16gx2,
    linux_nvidia_26_H200_141gx8,
)
from tests.utils.scheduler import compare_candidates
from gpustack.utils.unit import byte_to_gib
from gpustack.utils.model_config import safe_pretrained_config_from_dict


def expected_candidate(
    worker_id, worker_name, gpu_indexes, vram, subworkers=None, ram=None, score=None
):
    candidate = {
        "worker_id": worker_id,
        "worker_name": worker_name,
        "gpu_indexes": gpu_indexes,
        "is_unified_memory": False,
        "vram": vram,
        "subordinate_workers": subworkers or [],
        "vram_utilization": 0.9,
    }

    if score is not None:
        candidate["score"] = score

    if ram is not None:
        candidate["ram"] = ram
    return candidate


@pytest.mark.parametrize(
    "architecture,expected_gmu",
    [
        ("Qwen3ForSequenceClassification", 0.9),
        ("Qwen3VLForConditionalGeneration", 0.9),
        ("Qwen3VLForSequenceClassification", 0.9),
        ("BertForSequenceClassification", 0),
    ],
)
@pytest.mark.asyncio
async def test_reranker_candidate_vram_reservation(config, architecture, expected_gmu):
    worker = linux_nvidia_1_4090_24gx1()
    model = new_model(
        1,
        "reranker",
        huggingface_repo_id="test/reranker",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.RERANKER],
    )
    selector = VLLMResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = SimpleNamespace(
        architectures=[architecture],
        num_attention_heads=8,
        max_position_embeddings=32768,
    )
    weight_vram = 2 * 1024**3
    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=pretrained),
        ),
        patch(
            "gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram",
            new=AsyncMock(return_value=weight_vram),
        ),
    ):
        candidates = await selector.select_candidates([worker])

    assert len(candidates) == 1
    card_vram = worker.status.gpu_devices[0].memory.total
    expected_vram = int(card_vram * expected_gmu) if expected_gmu else weight_vram
    assert candidates[0].computed_resource_claim.vram == {0: expected_vram}


@pytest.mark.parametrize(
    "case_name, m, workers, expected_candidates, final_candidate_index",
    [
        # Manually select two GPUs from 2 worker.
        # Check point:
        # - Candidate selection correctness.
        (
            "manual_select_1+1_gpus_2_workers",
            make_model(2, ["host4090:cuda:0", "host-2-4090:cuda:0"]),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_nvidia_3_4090_24gx1(),
            ],
            [
                expected_candidate(
                    2,
                    "host4090",
                    [0],
                    {0: 23413653504},
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=12,
                            worker_ip="192.168.50.4",
                            total_gpus=1,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                is_unified_memory=False,
                                vram={0: 23181498777},
                                vram_utilization=0.9,
                            ),
                        )
                    ],
                )
            ],
            0,
        ),
        # Manually select 2 GPUs from 2 worker with gpus_per_replica=1.
        # Check point:
        # - Candidate should occupy 1 GPUs; 1 GPUs remain unused.
        (
            "manual_select_1+1_gpus_2_workers_with_gpus_per_replica",
            make_model(1, ["host4090:cuda:0", "host-2-4090:cuda:0"]),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_nvidia_3_4090_24gx1(),
            ],
            [
                expected_candidate(2, "host4090", [0], {0: 23413653504}),
                expected_candidate(12, "host-2-4090", [0], {0: 23181498777}),
            ],
            1,
        ),
        # Manually select 3 GPUs from worker1 and 1 GPU from worker2.
        # Check point:
        # - Candidate selection correctness.
        # - Main inference worker should pick the worker with most GPUs.
        # - Subordinate worker assignment correctness.
        (
            "manual_select_3+2_gpus_2_workers",
            make_model(
                4,
                [
                    "host4090:cuda:0",
                    "host-4-4080:cuda:0",
                    "host-4-4080:cuda:1",
                    "host-4-4080:cuda:2",
                ],
            ),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_nvidia_4_4080_16gx4(),
            ],
            [
                expected_candidate(
                    5,
                    "host-4-4080",
                    [0, 1, 2],
                    {
                        0: 15454332518,
                        1: 15454332518,
                        2: 15454332518,
                    },
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.3",
                            total_gpus=1,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={0: 23413653504},
                                vram_utilization=0.9,
                            ),
                        )
                    ],
                )
            ],
            0,
        ),
        # Manually select 3 GPUs from worker1 and 1 GPU from worker2, set gpus_per_replica=2.
        # Check point:
        # - Candidate should occupy 2 GPUs; 2 GPUs remain unused.
        (
            "manual_select_3+1_gpus_2_workers_with_gpus_per_replica_2",
            make_model(
                2,
                [
                    "host4090:cuda:0",
                    "host-4-4080:cuda:0",
                    "host-4-4080:cuda:1",
                    "host-4-4080:cuda:2",
                ],
            ),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_nvidia_4_4080_16gx4(),
            ],
            [
                expected_candidate(
                    5,
                    "host-4-4080",
                    [0, 1],
                    {
                        0: 15454332518,
                        1: 15454332518,
                    },
                )
            ],
            0,
        ),
        # Manually select 4 GPUs from 3 workers.
        # Check point:
        # - Candidate selection correctness.
        (
            "manual_select_2+1+1_gpus_3_workers",
            make_model(
                4,
                [
                    "llm01-A100:cuda:0",
                    "llm01-A100:cuda:1",
                    "llm02-A100:cuda:0",
                    "llm03-A100:cuda:0",
                ],
            ),
            [
                linux_nvidia_5_a100_80gx2(),
                linux_nvidia_6_a100_80gx2(),
                linux_nvidia_7_a100_80gx2(),
            ],
            [
                expected_candidate(
                    8,
                    "llm01-A100",
                    [0, 1],
                    {
                        0: 77309411328,
                        1: 77309411328,
                    },
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=9,
                            worker_ip="192.168.50.11",
                            total_gpus=1,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={0: 77309411328},
                                vram_utilization=0.9,
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=10,
                            worker_ip="192.168.50.12",
                            total_gpus=1,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={0: 77309411328},
                                vram_utilization=0.9,
                            ),
                        ),
                    ],
                )
            ],
            0,
        ),
        # Auto schedule to 2 workers with 16 GPUs each for DeepSeek-R1 model.
        # Check point:
        # - Candidate selection correctness.
        (
            "auto_schedule_16_gpus_2_workers_deepseek_r1",
            make_model(0, None, "deepseek-ai/DeepSeek-R1"),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_nvidia_3_4090_24gx1(),
                linux_nvidia_22_H100_80gx8(),
                linux_nvidia_23_H100_80gx8(),
                linux_nvidia_24_H100_80gx8(),
                linux_nvidia_25_H100_80gx8(),
            ],
            [
                expected_candidate(
                    22,
                    "host22-h100",
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    {
                        0: 77309411328,
                        1: 77309411328,
                        2: 77309411328,
                        3: 77309411328,
                        4: 77309411328,
                        5: 77309411328,
                        6: 77309411328,
                        7: 77309411328,
                    },
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=23,
                            worker_ip="192.168.50.23",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={
                                    0: 77309411328,
                                    1: 77309411328,
                                    2: 77309411328,
                                    3: 77309411328,
                                    4: 77309411328,
                                    5: 77309411328,
                                    6: 77309411328,
                                    7: 77309411328,
                                },
                            ),
                        ),
                    ],
                )
            ],
            0,
        ),
        # Auto select 3 GPUs distributedly from 3 worker for PP3.
        # Check point:
        # - Candidate selection correctness.
        # - GPU count by PP size correctness.
        (
            "auto_schedule_1+1+1_gpus_3_workers_pp3",
            make_model(
                0,
                None,
                "Qwen/Qwen3-0.6B",
                backend_parameters=["--pipeline-parallel-size=3"],
            ),
            [
                linux_nvidia_0_4090_24gx1(),
                linux_nvidia_1_4090_24gx1(),
                linux_nvidia_3_4090_24gx1(),
            ],
            [
                expected_candidate(
                    103,
                    "host4090-0",
                    [0],
                    {0: 23413653504},
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.3",
                            total_gpus=1,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                is_unified_memory=False,
                                vram={0: 23413653504},
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=12,
                            worker_ip="192.168.50.4",
                            total_gpus=1,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                is_unified_memory=False,
                                vram={0: 23181498777},
                            ),
                        ),
                    ],
                )
            ],
            0,
        ),
        # Manually select 3 GPUs distributedly from 3 worker for PP3.
        # Check point:
        # - Candidate selection correctness.
        # - Manual scheduling with PP size correctness.
        (
            "manual_select_1+1+1_gpus_3_workers_pp3",
            make_model(
                0,
                [
                    "host4090-0:cuda:0",
                    "host4090:cuda:0",
                    "host-2-4090:cuda:0",
                ],
                "Qwen/Qwen3-0.6B",
                backend_parameters=["--pipeline-parallel-size=3"],
            ),
            [
                linux_nvidia_0_4090_24gx1(),
                linux_nvidia_1_4090_24gx1(),
                linux_nvidia_3_4090_24gx1(),
            ],
            [
                expected_candidate(
                    103,
                    "host4090-0",
                    [0],
                    {0: 23413653504},
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.3",
                            total_gpus=1,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                is_unified_memory=False,
                                vram={0: 23413653504},
                                vram_utilization=0.9,
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=12,
                            worker_ip="192.168.50.4",
                            total_gpus=1,
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                is_unified_memory=False,
                                vram={0: 23181498777},
                                vram_utilization=0.9,
                            ),
                        ),
                    ],
                )
            ],
            0,
        ),
        # Auto select 2 NPUs from 1 worker.
        # Check point:
        # - Candidate selection correctness.
        # - vLLM with NPUs.
        (
            "auto_schedule_2_npus_1_worker",
            make_model(
                0,
                None,
                "Qwen/Qwen3-30B-A3B",
            ),
            [
                linux_ascend_1_910b_64gx8(),
            ],
            [
                expected_candidate(
                    1,
                    "ascend_0",
                    [0, 1],
                    {0: 61847529062, 1: 61847529062},
                    [],
                )
            ],
            0,
        ),
        (
            "auto_schedule_embedding_model",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="BAAI/bge-base-en-v1.5",
                cpu_offloading=False,
                backend_parameters=[],
                categories=[CategoryEnum.EMBEDDING],
            ),
            [linux_nvidia_1_4090_24gx1()],
            [expected_candidate(2, "host4090", [0], {0: 1062417526})],
            0,
        ),
        # Auto schedule model with extended kv cache.
        # Check point:
        # - Candidate selection correctness.
        (
            "auto_schedule_model_with_extended_kv_cache",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen3-0.6B",
                cpu_offloading=False,
                extended_kv_cache=ExtendedKVCacheConfig(
                    enabled=True,
                    ram_size=8.0,  # 8GiB
                ),
            ),
            [linux_nvidia_1_4090_24gx1()],
            [expected_candidate(2, "host4090", [0], {0: 23413653504}, ram=8589934592)],
            0,
        ),
        # Auto schedule model with extended kv cache and ram ratio.
        # Check point:
        # - Candidate selection correctness.
        (
            "auto_schedule_model_with_extended_kv_cache_and_ram_ratio",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen3-0.6B",
                cpu_offloading=False,
                extended_kv_cache=ExtendedKVCacheConfig(
                    enabled=True,
                    ram_ratio=2.0,  # 2x of vram
                ),
            ),
            [linux_nvidia_1_4090_24gx1()],
            [expected_candidate(2, "host4090", [0], {0: 23413653504}, ram=46827307008)],
            0,
        ),
        # Auto schedule DeepSeekV32
        (
            "auto_schedule_deepseekv32",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="deepseek-ai/DeepSeek-V3.2",
                backend_version="0.11.0",
            ),
            [linux_nvidia_26_H200_141gx8()],
            [
                expected_candidate(
                    26,
                    "host26-h200",
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    {
                        0: 136360009728,
                        1: 136360009728,
                        2: 136360009728,
                        3: 136360009728,
                        4: 136360009728,
                        5: 136360009728,
                        6: 136360009728,
                        7: 136360009728,
                    },
                )
            ],
            0,
        ),
        # Auto schedule Qwen3-Embedding should respect gpu memory utilization setting.
        (
            "auto_schedule_qwen3_embedding",
            make_model(
                0,
                None,
                "Qwen/Qwen3-Embedding-0.6B",
                categories=[CategoryEnum.EMBEDDING],
            ),
            [
                linux_nvidia_0_4090_24gx1(),
            ],
            [
                expected_candidate(
                    103,
                    "host4090-0",
                    [0],
                    {0: 23413653504},
                    [],
                )
            ],
            0,
        ),
        # Auto schedule Qwen3-VL-Embedding should respect gpu memory utilization setting.
        (
            "auto_schedule_qwen3_vl_embedding",
            make_model(
                0,
                None,
                "Qwen/Qwen3-VL-Embedding-2B",
                categories=[CategoryEnum.EMBEDDING],
            ),
            [
                linux_nvidia_0_4090_24gx1(),
            ],
            [
                expected_candidate(
                    103,
                    "host4090-0",
                    [0],
                    {0: 23413653504},
                    [],
                )
            ],
            0,
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates(
    config, case_name, m, workers, expected_candidates, final_candidate_index
):
    with (
        patch(
            'gpustack.scheduler.scheduler.BackendFrameworkFilter._has_supported_runners',
            return_value=True,
        ),
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.placement_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.model_file_locality_scorer.async_session',
            return_value=mock_async_session(),
        ),
    ):
        m.backend = BackendEnum.VLLM.value

        mis = []

        resource_fit_selector = VLLMResourceFitSelector(
            config, m, mis, resource_view=ResourceView(mis)
        )
        placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

        actual_candidates = await resource_fit_selector.select_candidates(workers)
        actual_candidates = await placement_scorer.score(actual_candidates)
        # Supply the complete resource view so selection does not query storage.
        actual_candidate, _ = await scheduler.find_candidate(
            None, config, m, workers, mis, resource_view=ResourceView(mis)
        )

        try:
            assert len(actual_candidates) == len(expected_candidates)
            compare_candidates(actual_candidates, expected_candidates)
            compare_candidates(
                [actual_candidate], [expected_candidates[final_candidate_index]]
            )
        except AssertionError as e:
            raise AssertionError(f"Test case '{case_name}' failed: {str(e)}") from e


@pytest.mark.parametrize(
    "case_name, m, workers, expected_candidates, final_candidate_index",
    [
        # Headless mode sentinel (--data-parallel-backend mp) without explicit
        # TP/DP. Scheduler should fall through the vram-based multi-worker
        # path exactly like the ray path — sentinel only affects worker-side
        # command construction.
        # Check point:
        # - Headless sentinel does not break auto multi-worker scheduling.
        (
            "headless_auto_schedule_16_gpus_2_workers_deepseek_r1",
            make_model(
                0,
                None,
                "deepseek-ai/DeepSeek-R1",
                backend_parameters=["--data-parallel-backend=mp"],
            ),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_nvidia_3_4090_24gx1(),
                linux_nvidia_22_H100_80gx8(),
                linux_nvidia_23_H100_80gx8(),
                linux_nvidia_24_H100_80gx8(),
                linux_nvidia_25_H100_80gx8(),
            ],
            [
                expected_candidate(
                    22,
                    "host22-h100",
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    {
                        0: 77309411328,
                        1: 77309411328,
                        2: 77309411328,
                        3: 77309411328,
                        4: 77309411328,
                        5: 77309411328,
                        6: 77309411328,
                        7: 77309411328,
                    },
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=23,
                            worker_ip="192.168.50.23",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={
                                    0: 77309411328,
                                    1: 77309411328,
                                    2: 77309411328,
                                    3: 77309411328,
                                    4: 77309411328,
                                    5: 77309411328,
                                    6: 77309411328,
                                    7: 77309411328,
                                },
                            ),
                        ),
                    ],
                )
            ],
            0,
        ),
        # Issue #5089 regression: TP=8 DP=2 DP-Local=1 in headless mode on a
        # 2x8 GPU H100 cluster. Prior to the fix --data-parallel-size-local
        # was parsed only when on the same line as other args, causing the
        # scheduler to reject otherwise valid candidates.
        # Check point:
        # - world_size = TP * DP = 16 (not multiplied by DPL).
        # - Multi-worker auto-select returns 2x H100 workers, 8 GPU each.
        (
            "headless_5089_tp8_dp2_dpl1_2x_h100",
            make_model(
                0,
                None,
                "deepseek-ai/DeepSeek-R1",
                backend_parameters=[
                    "--tensor-parallel-size=8",
                    "--data-parallel-size=2",
                    "--data-parallel-size-local=1",
                    "--data-parallel-backend=mp",
                ],
            ),
            [
                linux_nvidia_22_H100_80gx8(),
                linux_nvidia_23_H100_80gx8(),
            ],
            [
                expected_candidate(
                    22,
                    "host22-h100",
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    {
                        0: 77309411328,
                        1: 77309411328,
                        2: 77309411328,
                        3: 77309411328,
                        4: 77309411328,
                        5: 77309411328,
                        6: 77309411328,
                        7: 77309411328,
                    },
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=23,
                            worker_ip="192.168.50.23",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={
                                    0: 77309411328,
                                    1: 77309411328,
                                    2: 77309411328,
                                    3: 77309411328,
                                    4: 77309411328,
                                    5: 77309411328,
                                    6: 77309411328,
                                    7: 77309411328,
                                },
                            ),
                        ),
                    ],
                )
            ],
            0,
        ),
        # Headless mode scaling to 3 nodes via DP=3 DP-Local=1.
        # Check point:
        # - world_size = TP * DP = 24, scheduler picks 3x H100 workers.
        # - The per-node DP-Local stays 1 (g_per_node=8, tp=8).
        (
            "headless_tp8_dp3_dpl1_3x_h100",
            make_model(
                0,
                None,
                "deepseek-ai/DeepSeek-R1",
                backend_parameters=[
                    "--tensor-parallel-size=8",
                    "--data-parallel-size=3",
                    "--data-parallel-size-local=1",
                    "--data-parallel-backend=mp",
                ],
            ),
            [
                linux_nvidia_22_H100_80gx8(),
                linux_nvidia_23_H100_80gx8(),
                linux_nvidia_24_H100_80gx8(),
            ],
            [
                expected_candidate(
                    22,
                    "host22-h100",
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    {
                        0: 77309411328,
                        1: 77309411328,
                        2: 77309411328,
                        3: 77309411328,
                        4: 77309411328,
                        5: 77309411328,
                        6: 77309411328,
                        7: 77309411328,
                    },
                    [
                        ModelInstanceSubordinateWorker(
                            worker_id=23,
                            worker_ip="192.168.50.23",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={
                                    0: 77309411328,
                                    1: 77309411328,
                                    2: 77309411328,
                                    3: 77309411328,
                                    4: 77309411328,
                                    5: 77309411328,
                                    6: 77309411328,
                                    7: 77309411328,
                                },
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=24,
                            worker_ip="192.168.50.24",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={
                                    0: 77309411328,
                                    1: 77309411328,
                                    2: 77309411328,
                                    3: 77309411328,
                                    4: 77309411328,
                                    5: 77309411328,
                                    6: 77309411328,
                                    7: 77309411328,
                                },
                            ),
                        ),
                    ],
                )
            ],
            0,
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_headless(
    config, case_name, m, workers, expected_candidates, final_candidate_index
):
    """
    Auto-scheduling under vLLM headless mode (sentinel `--data-parallel-backend mp`).
    Verifies that the scheduler still produces correct multi-worker candidates
    and that the #5089 fix (DP-Local parsing + world_size formula) holds.
    """
    with (
        patch(
            'gpustack.scheduler.scheduler.BackendFrameworkFilter._has_supported_runners',
            return_value=True,
        ),
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.placement_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.model_file_locality_scorer.async_session',
            return_value=mock_async_session(),
        ),
    ):
        m.backend = BackendEnum.VLLM.value

        mis = []

        resource_fit_selector = VLLMResourceFitSelector(
            config, m, mis, resource_view=ResourceView(mis)
        )
        placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

        actual_candidates = await resource_fit_selector.select_candidates(workers)
        actual_candidates = await placement_scorer.score(actual_candidates)
        actual_candidate, _ = await scheduler.find_candidate(
            None, config, m, workers, mis, resource_view=ResourceView(mis)
        )

        try:
            assert len(actual_candidates) == len(expected_candidates)
            compare_candidates(actual_candidates, expected_candidates)
            compare_candidates(
                [actual_candidate], [expected_candidates[final_candidate_index]]
            )
        except AssertionError as e:
            raise AssertionError(f"Test case '{case_name}' failed: {str(e)}") from e


@pytest.mark.parametrize(
    "case_name, m, workers, expected_candidates, final_candidate_index",
    [
        # Manually select 1 cuda gpu and 1 amd rocm gpu.
        # Check point:
        # - Candidate selection correctness, final candidate should be the cuda gpu.
        (
            "manual_select_1_cuda+1_rocm",
            make_model(1, ["host4090:cuda:0", "host01-7800:rocm:0"], "Qwen/Qwen3-0.6B"),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_rocm_1_7800_16gx1(),
            ],
            [
                {
                    "worker_id": 2,
                    "worker_name": "host4090",
                    "gpu_indexes": [0],
                    "gpu_type": "cuda",
                    "vram": {
                        0: 23413653504,
                    },
                    "score": 60.0,
                },
                {
                    "worker_id": 13,
                    "worker_name": "host01-7800",
                    "gpu_indexes": [0],
                    "gpu_type": "rocm",
                    "vram": {
                        0: 15446782771,
                    },
                    "score": 59.9999,
                },
            ],
            0,
        ),
        # Manually select 1 cuda gpu and 1 amd rocm gpu with gpus_per_replica=2.
        # Check point:
        # - No candidates.
        (
            "manual_select_1_cuda+1_rocm_with_gpus_per_replica_2",
            make_model(2, ["host4090:cuda:0", "host01-7800:rocm:0"], "Qwen/Qwen3-0.6B"),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_rocm_1_7800_16gx1(),
            ],
            [],
            None,
        ),
        # Manually select 2 cuda GPUs + 2 rocm GPUs and set gpus_per_replica=2.
        # Check point:
        # - Candidate should use 2 cuda GPUs.
        (
            "manual_select_2_cuda+2_rocm_with_gpus_per_replica_2",
            make_model(
                2,
                [
                    "host4080:cuda:0",
                    "host4080:cuda:1",
                    "host02-7800:rocm:0",
                    "host02-7800:rocm:1",
                ],
                "Qwen/Qwen3-0.6B",
            ),
            [
                linux_nvidia_2_4080_16gx2(),
                linux_rocm_2_7800_16gx2(),
            ],
            [
                {
                    "worker_id": 3,
                    "worker_name": "host4080",
                    "gpu_indexes": [0, 1],
                    "gpu_type": "cuda",
                    "vram": {
                        0: 15454332518,
                        1: 15454332518,
                    },
                    "score": 59.99999999844704,
                },
                {
                    "worker_id": 28,
                    "worker_name": "host02-7800",
                    "gpu_indexes": [0, 1],
                    "gpu_type": "rocm",
                    "vram": {
                        0: 15446782771,
                        1: 15446782771,
                    },
                    "score": 59.99999999922314,
                },
            ],
            1,
        ),
        # Manually select 1 cuda GPUs from mixed gpu worker + 1 cuda GPUs from cuda gpu worker and set gpus_per_replica=2.
        # Check point:
        # - Candidate should use 2 cuda GPUs.
        (
            "manual_select_1_cuda_from_mix+1_cuda_with_gpus_per_replica_2",
            make_model(2, ["host4080:cuda:0", "host-mix-01:cuda:0"], "Qwen/Qwen3-0.6B"),
            [
                linux_nvidia_2_4080_16gx2(),
                linux_mix_1_nvidia_4080_16gx1_rocm_7800_16gx1(),
            ],
            [
                {
                    "worker_id": 3,
                    "worker_name": "host4080",
                    "gpu_indexes": [0],
                    "gpu_type": "cuda",
                    "vram": {
                        0: 15454332518,
                    },
                    "score": 59.9999,
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=29,
                            worker_ip="192.168.50.31",
                            total_gpus=1,
                            gpu_type="cuda",
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={0: 15454332518},
                                vram_utilization=0.9,
                            ),
                        )
                    ],
                },
            ],
            0,
        ),
        # Auto select use single gpu from nvidia and amd workers.
        # Check point:
        # - Candidate selection correctness, final candidate should be the cuda gpu.
        (
            "auto_select_single_gpu_from_cuda+rocm",
            make_model(1, None, "Qwen/Qwen3-0.6B"),
            [
                linux_nvidia_1_4090_24gx1(),
                linux_rocm_1_7800_16gx1(),
            ],
            [
                {
                    "worker_id": 2,
                    "worker_name": "host4090",
                    "gpu_indexes": [0],
                    "gpu_type": "cuda",
                    "vram": {
                        0: 23413653504,
                    },
                    "score": 60.0,
                },
                {
                    "worker_id": 13,
                    "worker_name": "host01-7800",
                    "gpu_indexes": [0],
                    "gpu_type": "rocm",
                    "vram": {
                        0: 15446782771,
                    },
                    "score": 59.9999,
                },
            ],
            0,
        ),
        # Auto select single worker multi gpu from nvidia and amd workers.
        # Check point:
        # - Candidate selection correctness, final candidate should be the cuda gpu.
        (
            "auto_select_single_worker_multi_gpu_from_2_cuda+2_rocm_with_gpus_per_replica_2",
            make_model(2, None, "Qwen/Qwen3-8B"),
            [
                linux_nvidia_2_4080_16gx2(),
                linux_rocm_2_7800_16gx2(),
            ],
            [
                {
                    "worker_id": 3,
                    "worker_name": "host4080",
                    "gpu_indexes": [0, 1],
                    "gpu_type": "cuda",
                    "vram": {
                        0: 15454332518,
                        1: 15454332518,
                    },
                    "score": 59.99999999844704,
                },
                {
                    "worker_id": 28,
                    "worker_name": "host02-7800",
                    "gpu_indexes": [0, 1],
                    "gpu_type": "rocm",
                    "vram": {
                        0: 15446782771,
                        1: 15446782771,
                    },
                    "score": 59.99999999922314,
                },
            ],
            1,
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_from_different_gpu_types(
    config, case_name, m, workers, expected_candidates, final_candidate_index
):
    with (
        patch(
            'gpustack.scheduler.scheduler.BackendFrameworkFilter._has_supported_runners',
            return_value=True,
        ),
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.placement_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.model_file_locality_scorer.async_session',
            return_value=mock_async_session(),
        ),
    ):
        m.backend = BackendEnum.VLLM.value
        mis = []
        resource_fit_selector = VLLMResourceFitSelector(
            config, m, mis, resource_view=ResourceView(mis)
        )
        scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

        actual_candidates = await resource_fit_selector.select_candidates(workers)
        actual_candidates = await scorer.score(actual_candidates)
        actual_candidate, _ = await scheduler.find_candidate(
            None, config, m, workers, mis, resource_view=ResourceView(mis)
        )

        try:
            assert len(actual_candidates) == len(expected_candidates)
            compare_candidates(actual_candidates, expected_candidates)
            if final_candidate_index is not None:
                compare_candidates(
                    [actual_candidate], [expected_candidates[final_candidate_index]]
                )
        except AssertionError as e:
            raise AssertionError(f"Test case '{case_name}' failed: {str(e)}") from e


@pytest.mark.asyncio
async def test_auto_schedule_single_work_single_gpu(config):
    workers = [
        linux_nvidia_1_4090_24gx1(),
    ]
    m = make_model(1, None, "Qwen/Qwen3-32B")

    mis = [
        new_model_instance(
            10,
            "test-1",
            1,
            2,
            ModelInstanceStateEnum.RUNNING,
            [2],
            ComputedResourceClaim(
                is_unified_memory=False,
                offload_layers=10,
                total_layers=10,
                ram=0,
                vram={2: 500 * 1024 * 1024},
            ),
        ),
    ]

    resource_fit_selector = VLLMResourceFitSelector(
        config, m, mis, resource_view=ResourceView(mis)
    )
    placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

    with (
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.placement_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.model_file_locality_scorer.async_session',
            return_value=mock_async_session(),
        ),
    ):

        candidates = await resource_fit_selector.select_candidates(workers)
        _ = await placement_scorer.score(candidates)

        expect_msg = [
            """- The model requires approximately 75.23 GiB of VRAM.
- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at least 83.59 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- The current available GPU only has 24.23 GiB allocatable VRAM (100.00%)."""
        ]
        assert resource_fit_selector._messages == expect_msg


@pytest.mark.parametrize(
    "index, workers, model, expect_msg",
    [
        (
            1,
            [linux_nvidia_4_4080_16gx4()],
            make_model(1, None, "Qwen/Qwen2.5-Omni-7B"),
            [
                '- The model requires approximately 26.99 GiB of VRAM.\n'
                '- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at '
                'least 29.99 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.\n'
                '- Total number of attention heads (25) must be divisible by tensor parallel size (4).\n'
                '- The largest available worker has 63.97 GiB allocatable VRAM, 4/4 of GPUs '
                'meet the VRAM utilization ratio, providing 57.57 GiB of allocatable VRAM.'
            ],
        ),
        (
            2,
            [linux_nvidia_4_4080_16gx4()],
            make_model(1, None, "Qwen/Qwen3-32B"),
            [
                """- The model requires approximately 75.23 GiB of VRAM.
- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at least 83.59 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- The largest available worker has 63.97 GiB allocatable VRAM, 4/4 of GPUs meet the VRAM utilization ratio, providing 57.57 GiB of allocatable VRAM."""
            ],
        ),
        (
            3,
            [linux_nvidia_4_4080_16gx4()],
            make_model(1, None, "Qwen/Qwen2.5-Omni-7B"),
            [
                '- The model requires approximately 26.99 GiB of VRAM.\n'
                '- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at '
                'least 29.99 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.\n'
                '- Vocabulary size (10001) must be divisible by tensor parallel size (4).\n'
                '- The largest available worker has 63.97 GiB allocatable VRAM, 4/4 of GPUs '
                'meet the VRAM utilization ratio, providing 57.57 GiB of allocatable VRAM.'
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_auto_schedule_single_work_multi_gpu(
    config, index, workers, model, expect_msg
):
    m = model
    mis = []

    resource_fit_selector = VLLMResourceFitSelector(
        config, m, mis, resource_view=ResourceView(mis)
    )
    placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

    original_init_model_params = resource_fit_selector._init_model_parameters

    async def mock_init_model_parameters(self, workers):
        self._set_gpu_memory_utilization()
        if index == 1:
            # Simulate a scenario where the model's num_attention_heads cannot be evenly divided by the gpu_count through auto-scheduling.
            resource_fit_selector._num_attention_heads = 25
        elif index == 3:
            resource_fit_selector._model_params.vocab_size = 10001
        else:
            await original_init_model_params(workers)

    with (
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.placement_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.model_file_locality_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch.object(
            VLLMResourceFitSelector,
            '_init_model_parameters',
            new=mock_init_model_parameters,
        ),
    ):

        candidates = await resource_fit_selector.select_candidates(workers)
        _ = await placement_scorer.score(candidates)

        assert resource_fit_selector._messages == expect_msg


@pytest.mark.asyncio
async def test_tp_divisibility_checks_vision_heads_for_vllm(config):
    m = make_model(
        1,
        None,
        "Qwen/Qwen2.5-VL-7B-Instruct",
        backend_parameters=[],
    )
    m.backend = BackendEnum.VLLM

    resource_fit_selector = VLLMResourceFitSelector(
        config, m, [], resource_view=ResourceView([])
    )
    resource_fit_selector._num_attention_heads = 12
    resource_fit_selector._vision_num_attention_heads = 16
    resource_fit_selector._model_params.vocab_size = None

    assert not resource_fit_selector._is_tp_size_divisible(6)
    assert (
        resource_fit_selector._check_tp_size_divisibility(6)
        == "Total number of vision attention heads (16)"
        " must be divisible by tensor parallel size (6)."
    )


@pytest.mark.parametrize(
    "language_only_param",
    [
        "--language-model-only",
    ],
)
@pytest.mark.asyncio
async def test_tp_divisibility_skips_vision_heads_in_language_only_mode_for_vllm(
    config, language_only_param
):
    m = make_model(
        1,
        None,
        "Qwen/Qwen2.5-VL-7B-Instruct",
        backend_parameters=[language_only_param],
    )
    m.backend = BackendEnum.VLLM

    resource_fit_selector = VLLMResourceFitSelector(
        config, m, [], resource_view=ResourceView([])
    )
    resource_fit_selector._num_attention_heads = 12
    resource_fit_selector._vision_num_attention_heads = 16
    resource_fit_selector._model_params.vocab_size = None

    assert resource_fit_selector._is_tp_size_divisible(6)
    assert resource_fit_selector._check_tp_size_divisibility(6) is None


@pytest.mark.parametrize("manual_dp", [False, True])
def test_independent_vllm_manual_dp_preserves_selected_gpu_count(config, manual_dp):
    model = make_model(
        gpu_ids=["worker:cuda:0", "worker:cuda:1"],
        backend="vendor-vllm",
        backend_parameters=["--tensor-parallel-size=2", "--data-parallel-size=4"],
        env={"GPUSTACK_MANUAL_DP": "1"} if manual_dp else {},
    )

    def build_selector():
        return VLLMResourceFitSelector(
            config,
            model,
            [],
            resource_view=ResourceView([]),
            backend_family=BackendEnum.VLLM,
        )

    if manual_dp:
        assert build_selector()._gpu_count == 2
    else:
        with pytest.raises(ValueError, match="does not match the world size"):
            build_selector()


@pytest.mark.asyncio
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('distributed', [False, True])
@pytest.mark.parametrize('mode', ['internal', 'external'])
async def test_vllm_family_selects_cross_worker_topology(
    config, monkeypatch, manual, distributed, mode
):
    if mode == 'external':
        workers = [linux_nvidia_2_4080_16gx2(), linux_nvidia_2_4080_16gx2()]
        workers[1].id += 1
        workers[1].name += '-1'
        indexes = [0, 1]
        # External-LB may place a fragment of each local rank on both Workers.
        parameters = ['--data-parallel-external-lb', '--tp=2', '--dp=2', '--dpl=2']
    else:
        workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
        indexes = [0]
        parameters = ['--tp=2']
    model = make_model(
        gpus_per_replica=2 * len(indexes),
        gpu_ids=(
            [f'{worker.name}:cuda:{index}' for worker in workers for index in indexes]
            if manual
            else None
        ),
        backend='vendor-vllm',
        backend_version='nightly',
        backend_parameters=parameters,
        distributed_inference_across_workers=distributed,
    )
    selector = VLLMResourceFitSelector(
        config,
        model,
        [],
        resource_view=ResourceView([]),
        backend_family=BackendEnum.VLLM,
    )
    monkeypatch.setattr(selector, '_init_model_parameters', AsyncMock())
    selector._set_gpu_memory_utilization()
    monkeypatch.setattr(
        'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram',
        AsyncMock(return_value=1),
    )
    candidates = await selector.select_candidates(workers)
    if distributed or manual:
        [candidate] = candidates
        [follower] = candidate.subordinate_workers
        assert candidate.gpu_indexes == follower.gpu_indexes == indexes
        assert {candidate.worker.id, follower.worker_id} == {w.id for w in workers}
    else:
        assert candidates == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'existing_backend,role_backend,family,managed,allowed',
    [
        (BackendEnum.VLLM, None, None, False, False),
        ('vendor-vllm', None, BackendEnum.VLLM, False, False),
        ('other-vllm', None, BackendEnum.VLLM, False, False),
        ('vendor-vllm', None, BackendEnum.VLLM, True, True),
        ('vendor-vllm', None, None, False, True),
        ('vendor-vllm', None, BackendEnum.SGLANG, False, True),
        (BackendEnum.SGLANG, 'other-vllm', BackendEnum.VLLM, False, False),
        (BackendEnum.VLLM, 'other-sglang', BackendEnum.SGLANG, False, True),
    ],
)
async def test_manual_vllm_placement_checks_the_existing_distributed_engine(
    config, monkeypatch, existing_backend, role_backend, family, managed, allowed
):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    model = make_model(
        2,
        [f'{worker.name}:cuda:0' for worker in workers],
        backend='vendor-vllm',
        backend_parameters=['--tp=2'],
    )
    existing = make_model(
        backend=existing_backend,
        roles=[RoleSpec(name='decode', backend=role_backend)] if role_backend else None,
    )
    families_by_owner = {
        existing.owner_principal_id: (
            {role_backend or existing_backend: family} if family is not None else {}
        )
    }
    instance = new_model_instance(2, 'existing', existing.id, worker_id=workers[0].id)
    instance.model = existing
    instance.role = 'decode' if role_backend else None
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=workers[1].id)],
        workloads=[] if managed else None,
    )
    selector = VLLMResourceFitSelector(
        config,
        model,
        [instance],
        resource_view=ResourceView([instance]),
        backend_family=BackendEnum.VLLM,
        families_by_owner=families_by_owner,
    )
    monkeypatch.setattr(selector, '_init_model_parameters', AsyncMock())
    selector._set_gpu_memory_utilization()
    monkeypatch.setattr(
        'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram',
        AsyncMock(return_value=1),
    )

    candidates = await selector.select_candidates(workers)

    assert bool(candidates) is allowed
    if allowed:
        assert len(candidates[0].subordinate_workers) == 1


@pytest.fixture
def distributed_selector(config, monkeypatch):
    monkeypatch.setattr(
        'gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers',
        AsyncMock(
            return_value=SimpleNamespace(
                num_attention_heads=8, max_position_embeddings=8192
            )
        ),
    )
    monkeypatch.setattr(
        'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram',
        AsyncMock(return_value=1),
    )

    def build(model, instances, **kwargs):
        return VLLMResourceFitSelector(
            config, model, instances, resource_view=ResourceView(instances), **kwargs
        )

    return build


@pytest.mark.asyncio
@pytest.mark.parametrize('reverse_workers', [False, True])
@pytest.mark.parametrize(
    'gpu_ids, expected_workers',
    [
        (
            [
                'llm01-A100:cuda:0',
                'llm01-A100:cuda:1',
                'llm02-A100:cuda:0',
                'llm02-A100:cuda:1',
            ],
            ['llm01-A100', 'llm02-A100'],
        ),
        (
            [
                'llm02-A100:cuda:0',
                'llm02-A100:cuda:1',
                'llm01-A100:cuda:0',
                'llm01-A100:cuda:1',
            ],
            ['llm02-A100', 'llm01-A100'],
        ),
        (
            ['llm03-A100:cuda:0', 'llm01-A100:cuda:0', 'llm02-A100:cuda:0'],
            ['llm03-A100', 'llm01-A100', 'llm02-A100'],
        ),
        # A worker with more selected GPUs still comes first.
        (
            ['llm01-A100:cuda:0', 'llm02-A100:cuda:0', 'llm02-A100:cuda:1'],
            ['llm02-A100', 'llm01-A100'],
        ),
    ],
)
async def test_manual_multi_worker_placement_follows_gpu_selection_order(
    distributed_selector, reverse_workers, gpu_ids, expected_workers
):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ]
    if reverse_workers:
        workers.reverse()
    model = make_model(
        len(gpu_ids),
        gpu_ids,
        backend_parameters=[f'--pipeline-parallel-size={len(gpu_ids)}'],
    )

    [candidate] = await distributed_selector(model, []).select_candidates(workers)

    assert [
        candidate.worker.name,
        *(worker.worker_name for worker in candidate.subordinate_workers),
    ] == expected_workers


@pytest.mark.asyncio
@pytest.mark.parametrize('reverse_workers', [False, True])
@pytest.mark.parametrize(
    'main_worker, gpu_ids, expected_workers',
    [
        (
            'llm03-A100',
            ['llm01-A100:cuda:0', 'llm02-A100:cuda:0', 'llm03-A100:cuda:0'],
            ['llm03-A100', 'llm01-A100', 'llm02-A100'],
        ),
        # The named worker leads even when another worker has more selected GPUs.
        (
            'llm01-A100',
            ['llm02-A100:cuda:0', 'llm02-A100:cuda:1', 'llm01-A100:cuda:0'],
            ['llm01-A100', 'llm02-A100'],
        ),
        # A name outside the selection leaves the default order in place.
        (
            'llm03-A100',
            ['llm02-A100:cuda:0', 'llm01-A100:cuda:0'],
            ['llm02-A100', 'llm01-A100'],
        ),
        (
            '',
            ['llm02-A100:cuda:0', 'llm01-A100:cuda:0'],
            ['llm02-A100', 'llm01-A100'],
        ),
    ],
)
async def test_manual_multi_worker_placement_honors_main_worker_env(
    distributed_selector, reverse_workers, main_worker, gpu_ids, expected_workers
):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ]
    if reverse_workers:
        workers.reverse()
    model = make_model(
        len(gpu_ids),
        gpu_ids,
        backend_parameters=[f'--pipeline-parallel-size={len(gpu_ids)}'],
        env={'GPUSTACK_MAIN_WORKER': main_worker},
    )

    [candidate] = await distributed_selector(model, []).select_candidates(workers)

    assert [
        candidate.worker.name,
        *(worker.worker_name for worker in candidate.subordinate_workers),
    ] == expected_workers
    gpu_indexes = [candidate.gpu_indexes] + [
        worker.gpu_indexes for worker in candidate.subordinate_workers
    ]
    assert sum(len(indexes) for indexes in gpu_indexes) == len(gpu_ids)


def _distributed_instance(model, primary, follower, *, managed=False):
    instance = new_model_instance(2, 'existing', model.id, worker_id=primary)
    instance.model = model
    instance.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=follower)],
        workloads=[] if managed else None,
    )
    return instance


@pytest.mark.asyncio
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('occupied', [0, 1])
@pytest.mark.parametrize(
    'backend,existing_backend,existing_primary',
    [
        (BackendEnum.VLLM, BackendEnum.VLLM, True),
        (BackendEnum.VLLM, None, False),
        (None, BackendEnum.VLLM, True),
        (None, None, False),
    ],
)
async def test_ray_placement_skips_bound_workers_and_keeps_alternatives(
    distributed_selector, manual, occupied, backend, existing_backend, existing_primary
):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    busy = workers[occupied].id
    binding = (busy, 333) if existing_primary else (333, busy)
    existing = _distributed_instance(make_model(backend=existing_backend), *binding)

    def selector():
        ids = [f'{worker.name}:cuda:0' for worker in workers] if manual else None
        model = make_model(2, ids, backend=backend, backend_parameters=['--tp=2'])
        return distributed_selector(model, [existing])

    blocked = selector()
    assert await blocked.select_candidates(workers) == []
    message = '\n'.join(blocked.get_messages())
    assert 'Ray' in message
    assert '\n\n' not in message

    workers.append(linux_nvidia_0_4090_24gx1())
    [candidate] = await selector().select_candidates(workers)
    assert set(member_worker_ids(candidate)) == {w.id for w in workers} - {busy}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'main_worker, reason',
    [
        ('llm03-A100', 'not available for this placement'),
        ('llm04-A100', 'no GPUs are selected on it'),
    ],
)
async def test_manual_placement_warns_when_main_worker_cannot_lead(
    distributed_selector, caplog, main_worker, reason
):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ]
    model = make_model(
        2,
        [f'{worker.name}:cuda:0' for worker in workers],
        backend=BackendEnum.VLLM,
        backend_parameters=['--pipeline-parallel-size=2'],
        env={'GPUSTACK_MAIN_WORKER': main_worker},
    )
    # Ray allows one distributed instance per worker, so llm03 is filtered out.
    existing = _distributed_instance(
        make_model(backend=BackendEnum.VLLM), workers[2].id, 333
    )

    [candidate] = await distributed_selector(model, [existing]).select_candidates(
        workers
    )

    assert member_worker_ids(candidate) == [workers[0].id, workers[1].id]
    [warning] = [r for r in caplog.records if 'GPUSTACK_MAIN_WORKER' in r.message]
    assert warning.levelname == 'WARNING'
    assert main_worker in warning.message
    assert reason in warning.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'env, expected_workers, overcommit',
    [
        ({}, ['llm02-A100', 'llm03-A100'], False),
        ({'GPUSTACK_MAIN_WORKER': 'llm01-A100'}, ['llm01-A100', 'llm02-A100'], True),
        ({'GPUSTACK_MAIN_WORKER': 'llm03-A100'}, ['llm03-A100', 'llm02-A100'], False),
    ],
)
async def test_manual_main_worker_takes_precedence_over_free_vram(
    distributed_selector, caplog, env, expected_workers, overcommit
):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ]
    holder = new_model_instance(2, 'holder', 2, worker_id=workers[0].id)
    holder.gpu_indexes = [0]
    holder.computed_resource_claim = ComputedResourceClaim(
        ram=0, vram={0: workers[0].status.gpu_devices[0].memory.total // 2}
    )
    model = make_model(
        2,
        [f'{worker.name}:cuda:0' for worker in workers],
        backend_parameters=['--pipeline-parallel-size=2'],
        env=env,
    )

    [candidate] = await distributed_selector(model, [holder]).select_candidates(workers)

    assert [
        candidate.worker.name,
        *(worker.worker_name for worker in candidate.subordinate_workers),
    ] == expected_workers
    assert bool(candidate.overcommit) is overcommit
    assert 'GPUSTACK_MAIN_WORKER' not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize('main_worker', ['llm01-A100', 'host01-7800'])
async def test_manual_main_worker_selects_the_gpu_type_of_its_group(
    distributed_selector, main_worker
):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_rocm_1_7800_16gx1(),
        linux_rocm_2_7800_16gx2(),
    ]
    model = make_model(
        2,
        [f'{w.name}:{w.status.gpu_devices[0].type}:0' for w in workers],
        backend_parameters=['--pipeline-parallel-size=2'],
        env={'GPUSTACK_MAIN_WORKER': main_worker},
    )

    candidates = await distributed_selector(model, []).select_candidates(workers)

    assert [candidate.worker.name for candidate in candidates] == [main_worker]


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [1, 2])
async def test_manual_mp_uses_disjoint_worker_pairs(
    distributed_selector, monkeypatch, replicas
):
    monkeypatch.setattr(
        'gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers',
        AsyncMock(
            return_value=SimpleNamespace(
                num_attention_heads=32, max_position_embeddings=8192
            )
        ),
    )
    workers = [
        linux_nvidia_22_H100_80gx8(),
        linux_nvidia_23_H100_80gx8(),
        linux_nvidia_24_H100_80gx8(),
        linux_nvidia_25_H100_80gx8(),
    ]
    model = make_model(
        16,
        [f"{worker.name}:cuda:{i}" for worker in workers for i in range(8)],
        backend=BackendEnum.VLLM,
        backend_parameters=[
            "--tp=16",
            "--distributed-executor-backend=mp",
            "--gpu-memory-utilization=0.8",
        ],
    )
    model.replicas = replicas
    offer = await count_offer_slots(
        lambda instances: distributed_selector(model, instances), workers, [], limit=2
    )

    assert offer.unavailable is None
    assert offer.slots == 2, offer.notes
    for candidate, pair in zip(offer.placements, (workers[:2], workers[2:])):
        assert set(member_worker_ids(candidate)) == {worker.id for worker in pair}
        [subordinate] = candidate.subordinate_workers
        assert candidate.gpu_indexes == subordinate.gpu_indexes == list(range(8))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'parameters,manual_dp,slots',
    [
        (['--tp=2'], False, 1),
        (['--tp=2', '--distributed-executor-backend=mp'], False, 2),
        (['--dp=2', '--data-parallel-external-lb'], False, 2),
        (['--dp=2', '--data-parallel-external-lb'], True, 1),
    ],
)
async def test_distributed_capacity_respects_ray_ports(
    distributed_selector, parameters, manual_dp, slots
):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    model = make_model(
        backend=BackendEnum.VLLM,
        backend_parameters=[*parameters, '--gpu-memory-utilization=0.4'],
        env={'GPUSTACK_MANUAL_DP': '1'} if manual_dp else {},
    )
    offer = await count_offer_slots(
        lambda instances: distributed_selector(model, instances), workers, [], limit=2
    )
    assert offer.unavailable is None
    assert offer.slots == slots


@pytest.mark.asyncio
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize(
    'width,parameters',
    [
        (1, ['--tp=1']),
        (2, ['--tp=2', '--distributed-executor-backend=mp']),
        (2, ['--dp=2', '--data-parallel-external-lb']),
    ],
)
async def test_single_node_and_mp_can_use_a_ray_leader(
    distributed_selector, manual, width, parameters
):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()][:width]
    ids = [f'{worker.name}:cuda:0' for worker in workers] if manual else None
    model = make_model(
        width, ids, backend=BackendEnum.VLLM, backend_parameters=parameters
    )
    existing = _distributed_instance(
        make_model(backend=BackendEnum.VLLM), workers[0].id, 333
    )
    selector = distributed_selector(model, [existing])
    [candidate] = await selector.select_candidates(workers)
    assert member_worker_ids(candidate) == [worker.id for worker in workers]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'family,executor,managed,allowed',
    [
        (BackendEnum.VLLM, 'ray', False, False),
        (BackendEnum.VLLM, 'mp', False, True),
        (BackendEnum.VLLM, 'ray', True, True),
        (BackendEnum.SGLANG, 'ray', False, True),
    ],
)
async def test_ray_placement_uses_the_existing_role_launcher(
    distributed_selector, family, executor, managed, allowed
):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    role = RoleSpec(
        name='decode',
        backend='vendor',
        backend_parameters=[f'--distributed-executor-backend={executor}'],
    )
    model = make_model(backend=BackendEnum.SGLANG, roles=[role], owner_principal_id=7)
    existing = _distributed_instance(model, workers[0].id, 333, managed=managed)
    existing.role = role.name
    selector = distributed_selector(
        make_model(backend=BackendEnum.VLLM, backend_parameters=['--tp=2']),
        [existing],
        families_by_owner={7: {'vendor': family}},
    )
    assert bool(await selector.select_candidates(workers)) is allowed


@pytest.mark.asyncio
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize(
    'started,saved,current,allowed',
    [
        ('ray', 'mp', True, False),
        ('mp', 'ray', True, True),
        ('ray', 'mp', False, True),
        ('mp', 'ray', False, False),
        ('ray', 'mp', None, True),
    ],
)
async def test_ray_placement_only_trusts_the_current_launch(
    distributed_selector, manual, started, saved, current, allowed
):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    model = make_model(
        backend=BackendEnum.VLLM,
        backend_parameters=[f'--distributed-executor-backend={saved}'],
    )
    existing = _distributed_instance(model, workers[0].id, 333)
    existing.backend = BackendEnum.VLLM
    existing.pid = 123 if current is not None else None
    existing.model_config_snapshot = ModelConfigSnapshot(
        backend_parameters=[f'--distributed-executor-backend={started}'],
        launch_identity=ModelInstanceLaunchIdentity.from_instance(existing),
    )
    if current is False:
        existing.restart_count = 1
    ids = [f'{worker.name}:cuda:0' for worker in workers] if manual else None
    target = make_model(2, ids, backend=BackendEnum.VLLM, backend_parameters=['--tp=2'])
    selector = distributed_selector(target, [existing])
    assert bool(await selector.select_candidates(workers)) is allowed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'backend,recorded,version,image,allowed',
    [
        (BackendEnum.VLLM, None, '0.18.0-custom', None, True),
        (BackendEnum.VLLM, None, None, 'private:1', True),
        ('vendor', BackendEnum.VLLM, None, None, False),
        ('vendor', BackendEnum.SGLANG, None, None, True),
    ],
)
async def test_ray_placement_uses_the_launched_backend(
    distributed_selector, backend, recorded, version, image, allowed
):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    model = make_model(backend=backend, owner_principal_id=7)
    existing = _distributed_instance(model, workers[0].id, 333)
    existing.backend = backend
    existing.backend_version = version
    existing.distributed_servers.recovery_backend = recorded
    existing.pid = 123
    existing.model_config_snapshot = ModelConfigSnapshot(
        backend_parameters=['--distributed-executor-backend=ray'] if recorded else [],
        image_name=image,
        launch_identity=ModelInstanceLaunchIdentity.from_instance(existing),
    )
    family = BackendEnum.SGLANG if recorded == BackendEnum.VLLM else BackendEnum.VLLM
    selector = distributed_selector(
        make_model(backend=BackendEnum.VLLM, backend_parameters=['--tp=2']),
        [existing],
        families_by_owner={7: {'vendor': family}},
    )
    assert bool(await selector.select_candidates(workers)) is allowed


@pytest.mark.asyncio
async def test_auto_schedule_multi_work_multi_gpu(config):
    workers = [linux_nvidia_2_4080_16gx2(), linux_nvidia_2_4080_16gx2()]
    workers[1].id += 1
    workers[1].name += "-1"
    m = make_model(2, None, "Qwen/Qwen3-32B")
    mis = []

    resource_fit_selector = VLLMResourceFitSelector(
        config, m, mis, resource_view=ResourceView(mis)
    )
    placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

    with (
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.placement_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.model_file_locality_scorer.async_session',
            return_value=mock_async_session(),
        ),
    ):

        candidates = await resource_fit_selector.select_candidates(workers)
        _ = await placement_scorer.score(candidates)

        expect_msg = [
            """- The model requires approximately 75.23 GiB of VRAM.
- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at least 83.59 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- The optimal combination ['host4080', 'host4080-1'] provides 57.57 GiB of allocatable VRAM.
- Cannot find a suitable worker combination to run the model in distributed mode. If you are confident that the resources are sufficient, you may manually schedule the model by selecting the workers and GPUs."""
        ]

        assert resource_fit_selector._messages == expect_msg


@pytest.mark.asyncio
async def test_manual_schedule_multi_work_multi_gpu(config):
    workers = [
        linux_nvidia_1_4090_24gx1(),
        linux_nvidia_3_4090_24gx1(),
    ]

    m = make_model(2, ["host4090:cuda:0", "host-2-4090:cuda:0"], "Qwen/Qwen3-32B")
    mis = [
        new_model_instance(
            10,
            "test-1",
            1,
            2,
            ModelInstanceStateEnum.RUNNING,
            [0],
            ComputedResourceClaim(
                is_unified_memory=False,
                offload_layers=10,
                total_layers=10,
                ram=0,
                vram={0: 0},
            ),
        ),
        new_model_instance(
            11,
            "test-2",
            1,
            12,
            ModelInstanceStateEnum.RUNNING,
            [0],
            ComputedResourceClaim(
                is_unified_memory=False,
                offload_layers=10,
                total_layers=10,
                ram=0,
                vram={0: 0},
            ),
        ),
    ]

    resource_fit_selector = VLLMResourceFitSelector(
        config, m, mis, resource_view=ResourceView(mis)
    )
    placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

    resource_fit_selector2 = VLLMResourceFitSelector(
        config, m, mis, resource_view=ResourceView(mis)
    )
    placement_scorer2 = PlacementScorer(m, mis, resource_view=ResourceView(mis))

    with (
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.placement_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.model_file_locality_scorer.async_session',
            return_value=mock_async_session(),
        ),
    ):

        candidates = await resource_fit_selector.select_candidates(workers)
        _ = await placement_scorer.score(candidates)

        expect_msg = [
            """- The model requires approximately 75.23 GiB of VRAM.
- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at least 83.59 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Selected GPUs have 47.22 GiB allocatable VRAM, 2/2 of GPUs meet the VRAM utilization ratio, providing 43.40 GiB of allocatable VRAM."""
        ]

        assert resource_fit_selector._messages == expect_msg

        # case 2

        for worker in workers:
            worker.system_reserved.vram = 12000000000

        candidates2 = await resource_fit_selector2.select_candidates(workers)
        _ = await placement_scorer2.score(candidates2)

        expect_msg2 = [
            """- The model requires approximately 75.23 GiB of VRAM.
- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at least 83.59 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Selected GPUs have 25.87 GiB allocatable VRAM, 0/2 of GPUs meet the VRAM utilization ratio, providing 0.00 GiB of allocatable VRAM.
- 2/2 of GPUs do not have enough allocatable VRAM to meet the VRAM utilization ratio: worker host4090 GPU 0 has 13.05 of 24.23 GiB allocatable (53.9%); worker host-2-4090 GPU 0 has 12.81 of 23.99 GiB allocatable (53.4%)."""
        ]

        assert resource_fit_selector2.get_messages() == expect_msg2


@pytest.mark.parametrize(
    "pretrained_config, expect_num",
    [
        (
            {
                "_name_or_path": "Qwen/Qwen2.5-VL-72B-Instruct",
                "num_attention_heads": 64,
            },
            64,
        ),
        (
            {
                "model_type": "llama4",
                "vision_config": {
                    "model_type": "llama4_vision_model",
                    "num_attention_heads": 4,
                },
                "text_config": {
                    "model_type": "llama4_text",
                    "num_attention_heads": 10,
                },
            },
            10,
        ),
        (
            {
                "_name_or_path": "/mnt/petrelfs/wangweiyun/workspace_wwy/open_source/InternVL/internvl_chat/work_dirs/internvl_chat_v3_0/InternVL3_0-78B-MPO-try0-2/checkpoint-400",
                "llm_config": {
                    "num_attention_heads": 64,
                },
                "vision_config": {
                    "num_attention_heads": 25,
                },
            },
            64,
        ),
        (
            # case: num_attention_heads define error in config
            {
                "num_attention_heads": 128,
                "_name_or_path": "/mnt/petrelfs/wangweiyun/workspace_wwy/open_source/InternVL/internvl_chat/work_dirs/internvl_chat_v3_0/InternVL3_0-78B-MPO-try0-2/checkpoint-400",
                "llm_config": {
                    "num_attention_heads": 64,
                },
                "vision_config": {
                    "num_attention_heads": 25,
                },
            },
            64,
        ),
        (
            {
                # model_scope/LLM-Research/gemma-3-27b-it
                "text_config": {
                    "num_attention_heads": 32,
                },
                "vision_config": {
                    "num_attention_heads": 16,
                },
            },
            32,
        ),
        (
            # Qwen/Qwen2.5-Omni-7B
            {
                "thinker_config": {
                    "text_config": {
                        "num_attention_heads": 28,
                    }
                },
                "talker_config": {
                    "num_attention_heads": 12,
                },
            },
            28,
        ),
    ],
)
@pytest.mark.asyncio
async def test_num_attention_heads(config, pretrained_config, expect_num):
    class DictToObj:
        def __init__(self, dictionary):
            for key, value in dictionary.items():
                if isinstance(value, dict):
                    setattr(self, key, DictToObj(value))
                else:
                    setattr(self, key, value)

    pretrained_config_obj = DictToObj(pretrained_config)
    num_attention_heads = get_model_num_attention_heads(pretrained_config_obj)

    assert num_attention_heads == expect_num


@pytest.mark.parametrize(
    "pretrained_config, expect_num",
    [
        (
            {
                "vision_config": {
                    "num_attention_heads": 16,
                },
            },
            16,
        ),
        (
            {
                "vision_config": {
                    "num_heads": 16,
                },
            },
            16,
        ),
        (
            {
                "vision_config": {
                    "num_heads": 16,
                    "num_dummy_heads": 2,
                },
            },
            18,
        ),
        (
            {
                "vision_config": {
                    "num_heads": 16,
                    "num_dummy_heads": -2,
                },
            },
            16,
        ),
        (
            {
                "vision_config": {
                    "num_heads": "16",
                },
            },
            None,
        ),
        (
            {},
            None,
        ),
    ],
)
def test_vision_num_attention_heads(pretrained_config, expect_num):
    class DictToObj:
        def __init__(self, dictionary):
            for key, value in dictionary.items():
                if isinstance(value, dict):
                    setattr(self, key, DictToObj(value))
                else:
                    setattr(self, key, value)

    assert get_model_vision_num_attention_heads(pretrained_config) == expect_num
    assert (
        get_model_vision_num_attention_heads(DictToObj(pretrained_config)) == expect_num
    )


@pytest.mark.parametrize("allow_global_access", [False, True])
@pytest.mark.parametrize("serialized", [False, True], ids=["auto", "worker"])
@pytest.mark.parametrize(
    "model_type,text_config,expected_heads,expected_kv_heads",
    [
        (
            "gemma4",
            {
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_global_key_value_heads": 2,
                "attention_k_eq_v": True,
            },
            16,
            8,
        ),
        (
            "gemma4",
            {
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "num_hidden_layers": 42,
                "attention_k_eq_v": False,
            },
            8,
            2,
        ),
        ("gemma4_unified", {}, 8, 4),
        ("diffusion_gemma", {}, 8, 4),
        ("embedding_gemma2", {}, 4, 2),
    ],
    ids=["gemma4-26b", "gemma4-e4b", "unified", "diffusion", "embedding"],
)
@pytest.mark.asyncio
async def test_heterogeneous_model_candidates(
    config,
    model_type,
    text_config,
    expected_heads,
    expected_kv_heads,
    serialized,
    allow_global_access,
):
    pretrained = AutoConfig.for_model(model_type, text_config=text_config)
    pretrained.text_config.allow_global_per_layer_attribute_access = allow_global_access
    if serialized:
        pretrained = safe_pretrained_config_from_dict(pretrained.to_dict())
    model = make_model(1, backend=BackendEnum.VLLM)
    selector = VLLMResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    worker = linux_nvidia_1_4090_24gx1()
    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=pretrained),
        ),
        patch(
            "gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram",
            new=AsyncMock(return_value=2 * 1024**3),
        ),
    ):
        candidates = await selector.select_candidates([worker])

    assert len(candidates) == 1
    assert selector._model_params.num_attention_heads == expected_heads
    assert selector._model_params.num_key_value_heads == expected_kv_heads
    assert selector._model_params.head_dim == 512
    if not serialized:
        assert (
            pretrained.text_config.allow_global_per_layer_attribute_access
            == allow_global_access
        )


@pytest.mark.parametrize("model_type", ["llama", "qwen3"])
def test_homogeneous_model_parameters(model_type):
    pretrained = AutoConfig.for_model(model_type)
    params = ModelParameters()

    params.from_model_pretrained_config(make_model(), pretrained)

    assert params.num_attention_heads == pretrained.num_attention_heads
    assert params.num_attention_heads_per_layer is None
    assert params.num_key_value_heads == pretrained.num_key_value_heads
    assert params.head_dim == (
        pretrained.head_dim or pretrained.hidden_size // pretrained.num_attention_heads
    )


@pytest.mark.parametrize("wrapped", [False, True], ids=["text", "multimodal"])
@pytest.mark.parametrize(
    "attention_config,expected_kv_heads,expected_head_dim",
    [
        (
            {
                "num_key_value_heads": None,
                "per_layer_config": {"1": {"num_key_value_heads": 4}},
            },
            16,
            256,
        ),
        ({"per_layer_config": {"1": {"num_attention_heads": 32}}}, 4, 256),
        (
            {"head_dim": None, "per_layer_config": {"1": {"head_dim": 128}}},
            4,
            256,
        ),
        (
            {
                "num_key_value_heads": None,
                "head_dim": None,
                "per_layer_config": {
                    "1": {
                        "num_attention_heads": 32,
                        "num_key_value_heads": 4,
                        "head_dim": 128,
                    }
                },
            },
            16,
            256,
        ),
        (
            {
                "head_dim": 128,
                "per_layer_config": {"1": {"num_attention_heads": 32}},
            },
            4,
            128,
        ),
        (
            {
                "num_key_value_heads": None,
                "per_layer_config": {"1": {"num_attention_heads": 32}},
            },
            32,
            256,
        ),
        (
            {
                "num_key_value_heads": None,
                "head_dim": None,
                "per_layer_config": {"1": {"head_dim": 128}},
            },
            16,
            256,
        ),
    ],
    ids=[
        "optional-kv",
        "derived-dim",
        "optional-dim",
        "combined",
        "explicit-dim",
        "global-kv-varying-heads",
        "global-kv-varying-dim",
    ],
)
def test_worker_heterogeneous_attention_defaults(
    attention_config, expected_kv_heads, expected_head_dim, wrapped
):
    raw_config = {
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 4096,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "max_position_embeddings": 8192,
        **attention_config,
    }
    if wrapped:
        raw_config = {"text_config": raw_config}
    pretrained = safe_pretrained_config_from_dict(raw_config)
    params = ModelParameters()

    params.from_model_pretrained_config(make_model(), pretrained)

    assert params.num_key_value_heads == expected_kv_heads
    assert params.head_dim == expected_head_dim


@pytest.mark.parametrize("tp_size,invalid_heads", [(8, None), (64, 96), (96, 64)])
@pytest.mark.asyncio
async def test_heterogeneous_attention_heads_tp_divisibility(
    config, tp_size, invalid_heads
):
    pretrained = PretrainedConfig(
        architectures=["TestForCausalLM"],
        text_config={
            "num_hidden_layers": 2,
            "num_attention_heads": 64,
            "vocab_size": 98304,
            "per_layer_config": {1: {"num_attention_heads": 96}},
        },
    )
    selector = VLLMResourceFitSelector(
        config,
        make_model(1, backend=BackendEnum.VLLM),
        [],
        resource_view=ResourceView([]),
    )
    with patch(
        "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
        new=AsyncMock(return_value=pretrained),
    ):
        await selector._init_model_parameters([])

    assert selector._model_params.num_attention_heads == 96
    assert selector._is_tp_size_divisible(tp_size) == (invalid_heads is None)
    if invalid_heads is None:
        assert selector._check_tp_size_divisibility(tp_size) is None
    else:
        assert selector._check_tp_size_divisibility(tp_size) == (
            f"Total number of attention heads ({invalid_heads})"
            f" must be divisible by tensor parallel size ({tp_size})."
        )


@pytest.mark.asyncio
async def test_model_parameters_preserve_unrelated_config_errors(config):
    class InvalidConfig:
        @property
        def num_key_value_heads(self):
            raise RuntimeError("invalid configuration")

    selector = VLLMResourceFitSelector(
        config,
        make_model(1, backend=BackendEnum.VLLM),
        [],
        resource_view=ResourceView([]),
    )
    with patch(
        "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
        new=AsyncMock(return_value=InvalidConfig()),
    ):
        with pytest.raises(ValueError, match="invalid configuration"):
            await selector._init_model_parameters([])


@pytest.mark.parametrize(
    "index, workers, model, expect_msg",
    [
        # Overcommit when used all selected GPUs
        (
            1,
            [linux_nvidia_4_4080_16gx4()],
            make_model(
                2, ["host-4-4080:cuda:0", "host-4-4080:cuda:1"], "Qwen/Qwen3-32B"
            ),
            [
                """- The model requires approximately 75.23 GiB of VRAM.
- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at least 83.59 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Selected GPUs have 31.98 GiB allocatable VRAM, 2/2 of GPUs meet the VRAM utilization ratio, providing 28.79 GiB of allocatable VRAM."""
            ],
        ),
        # Overcommit when partially used selected GPUs
        (
            2,
            [linux_nvidia_4_4080_16gx4()],
            make_model(
                2,
                [
                    "host-4-4080:cuda:0",
                    "host-4-4080:cuda:1",
                    "host-4-4080:cuda:2",
                    "host-4-4080:cuda:3",
                ],
                "Qwen/Qwen3-32B",
            ),
            [
                """- The model requires approximately 75.23 GiB of VRAM.
- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at least 83.59 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Using worker host-4-4080 GPU indexes [0, 1] out of 4 selected devices.
- Used GPUs provide 31.98 GiB allocatable VRAM, 2/2 of GPUs meet the VRAM utilization ratio, providing 28.79 GiB of allocatable VRAM."""
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_output_schedule_msg(config, index, workers, model, expect_msg):
    m = model
    mis = []

    resource_fit_selector = VLLMResourceFitSelector(
        config, m, mis, resource_view=ResourceView(mis)
    )
    placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

    with (
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.placement_scorer.async_session',
            return_value=mock_async_session(),
        ),
        patch(
            'gpustack.policies.scorers.model_file_locality_scorer.async_session',
            return_value=mock_async_session(),
        ),
    ):

        candidates = await resource_fit_selector.select_candidates(workers)
        _ = await placement_scorer.score(candidates)

        assert resource_fit_selector._messages == expect_msg


@pytest.mark.asyncio
async def test_lora_vram_claim_in_output_schedule_msg(config):
    """
    When LoRA adapters are configured, estimate_model_vram includes LoRA weights in
    (base + lora) * 1.2 + 2 GiB framework overhead; the schedule message reflects the
    combined claim (insufficient VRAM on available workers).
    """
    base_bytes = 56 * 1024**3
    lora_bytes = 8 * 1024**3
    lora_repo = "user/lora-adapter-vram-test"
    expected_vram = int((base_bytes + lora_bytes) * 1.2) + 2 * 1024**3
    expected_gib = byte_to_gib(expected_vram)
    expected_total_gib = byte_to_gib(int(expected_vram / 0.9))

    # Minimal HF-like config so _init_model_parameters does not download from the hub.
    mock_pretrained = SimpleNamespace(
        architectures=["Qwen2ForCausalLM"],
        num_attention_heads=64,
        num_key_value_heads=8,
        hidden_size=4096,
        vocab_size=152064,
        num_hidden_layers=64,
        torch_dtype="bfloat16",
        max_position_embeddings=32768,
    )

    def fake_get_model_weight_size(model, token=None):
        if model.huggingface_repo_id == lora_repo:
            return lora_bytes
        return base_bytes

    workers = [linux_nvidia_4_4080_16gx4()]
    m = make_model(
        1,
        None,
        "Qwen/Qwen3-32B",
        lora_list=[
            LoraListEntry(
                lora_name="adapter1",
                lora_repo_name=lora_repo,
                source=SourceEnum.HUGGING_FACE.value,
            )
        ],
    )
    mis = []

    resource_fit_selector = VLLMResourceFitSelector(
        config, m, mis, resource_view=ResourceView(mis)
    )
    placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=mock_pretrained),
        ),
        patch(
            "gpustack.policies.utils.get_model_weight_size",
            side_effect=fake_get_model_weight_size,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all_by_ids",
            return_value=workers,
        ),
        patch(
            "gpustack.policies.worker_filters.backend_framework_filter.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.policies.scorers.placement_scorer.async_session",
            return_value=mock_async_session(),
        ),
        patch(
            "gpustack.policies.scorers.model_file_locality_scorer.async_session",
            return_value=mock_async_session(),
        ),
    ):
        candidates = await resource_fit_selector.select_candidates(workers)
        _ = await placement_scorer.score(candidates)

    expect_msg = [
        f"""- The model requires approximately {expected_gib} GiB of VRAM.
- With --gpu-memory-utilization=0.9, all GPUs combined need to provide at least {expected_total_gib} GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- The largest available worker has 63.97 GiB allocatable VRAM, 4/4 of GPUs meet the VRAM utilization ratio, providing 57.57 GiB of allocatable VRAM."""
    ]
    assert resource_fit_selector._messages == expect_msg


@pytest.mark.asyncio
async def test_a_shared_kv_cache_books_no_host_ram(config):
    """`ram_ratio` sizes the cache the engine offloads into host memory, and a
    shared deployment has none — the cache service holds it, and `vllm.py`
    never injects `cpu_bytes_to_use_per_rank`. Booked anyway, and with the field defaulting
    to 1.2, a deployment whose author only picked a cache service reserved
    1.2x its VRAM claim of memory no process would take.

    Both modes in one test because the pair is the assertion: the local
    booking has to survive the change that removes the shared one.
    """
    workers = [linux_nvidia_1_4090_24gx1()]

    def _with_cache(name, **cache):
        m = new_model(
            1,
            name,
            1,
            huggingface_repo_id="Qwen/Qwen3-0.6B",
            cpu_offloading=False,
            extended_kv_cache=ExtendedKVCacheConfig(
                enabled=True, ram_ratio=2.0, **cache
            ),
        )
        m.backend = BackendEnum.VLLM.value
        return m

    local = _with_cache("local-cache")
    shared = _with_cache(
        "shared-cache", mode=KVCacheModeEnum.SHARED, cache_service_id=1
    )

    with (
        patch(
            'gpustack.scheduler.scheduler.BackendFrameworkFilter._has_supported_runners',
            return_value=True,
        ),
        patch('gpustack.schemas.workers.Worker.all_by_ids', return_value=workers),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
    ):
        local_candidates = await VLLMResourceFitSelector(
            config, local, [], resource_view=ResourceView([])
        ).select_candidates(workers)
        shared_candidates = await VLLMResourceFitSelector(
            config, shared, [], resource_view=ResourceView([])
        ).select_candidates(workers)

    assert len(local_candidates) == 1 and len(shared_candidates) == 1
    vram = sum(local_candidates[0].computed_resource_claim.vram.values())
    assert local_candidates[0].computed_resource_claim.ram == int(vram * 2.0)
    assert shared_candidates[0].computed_resource_claim.ram is None
    # The cards themselves are untouched by any of this.
    assert (
        shared_candidates[0].computed_resource_claim.vram
        == local_candidates[0].computed_resource_claim.vram
    )


@pytest.mark.asyncio
async def test_a_member_is_priced_by_what_it_reserves_not_by_its_weights(config):
    """The two differ by an order of magnitude on a fraction-based engine, and
    the refusal path has only this to go on: a 0.6B model whose weights want
    ~4 GiB still books 90% of a 24 GiB card. Reported as the weights figure, a
    group of two read as needing 8 GiB on a cluster of 24 GiB cards -- which
    looks like room to spare and is the opposite of the truth.
    """
    workers = [linux_nvidia_1_4090_24gx1()]
    m = new_model(
        1,
        "priced",
        1,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        cpu_offloading=False,
    )
    m.backend = BackendEnum.VLLM.value
    selector = VLLMResourceFitSelector(config, m, [], resource_view=ResourceView([]))

    with (
        patch(
            'gpustack.scheduler.scheduler.BackendFrameworkFilter._has_supported_runners',
            return_value=True,
        ),
        patch('gpustack.schemas.workers.Worker.all_by_ids', return_value=workers),
        patch(
            'gpustack.policies.worker_filters.backend_framework_filter.async_session',
            return_value=mock_async_session(),
        ),
    ):
        candidates = await selector.select_candidates(workers)

    claim = selector.get_resource_claim()
    card_total = workers[0].status.gpu_devices[0].memory.total
    booked = int(card_total * selector._gpu_memory_utilization)

    # What the card will actually hold, not what the weights measure.
    assert claim.vram == booked
    assert claim.vram > selector._vram_claim * 2
    # And it is the same number the placement itself carries.
    assert sum(candidates[0].computed_resource_claim.vram.values()) == booked


@pytest.mark.asyncio
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('local,accepted', [(None, True), (2, True), (1, False)])
@pytest.mark.parametrize(
    'flag',
    [
        '--data-parallel-external-lb',
        '--data-parallel-multi-port-external-lb',
        '--data-parallel-hybrid-lb',
    ],
)
async def test_managed_manual_and_auto_require_the_same_complete_group(
    config, manual, local, accepted, flag
):
    workers = [linux_nvidia_22_H100_80gx8(), linux_nvidia_23_H100_80gx8()]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:4]
    parameters = [flag, '--tp=2', '--dp=4']
    if local is not None:
        parameters.append(f'--dpl={local}')
    ids = [
        f'{worker.name}:cuda:{gpu.index}'
        for worker in workers
        for gpu in worker.status.gpu_devices
    ]
    if manual:
        workers = [linux_nvidia_22_H100_80gx8(), linux_nvidia_23_H100_80gx8()]
    model = make_model(
        8,
        ids if manual else None,
        backend=BackendEnum.VLLM,
        backend_parameters=parameters,
    )
    selector = VLLMResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    selector._set_gpu_memory_utilization()
    with (
        patch.object(selector, '_init_model_parameters', new=AsyncMock()),
        patch(
            'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram',
            new=AsyncMock(return_value=1),
        ),
    ):
        candidates = await selector.select_candidates(workers)
    assert bool(candidates) == accepted
    if accepted:
        candidate = candidates[0]
        assert candidate.worker.id == workers[0].id
        assert candidate.gpu_indexes == [0, 1, 2, 3]
        assert len(candidate.subordinate_workers) == 1
        assert candidate.subordinate_workers[0].worker_id == workers[1].id
        assert candidate.subordinate_workers[0].gpu_indexes == [0, 1, 2, 3]
        assert sum(candidate.computed_resource_claim.vram.values()) == sum(
            int(gpu.memory.total * 0.9) for gpu in workers[0].status.gpu_devices[:4]
        )


@pytest.mark.asyncio
async def test_hybrid_global_group_does_not_fit_one_local_allocation(config):
    worker = linux_nvidia_22_H100_80gx8()
    worker.status.gpu_devices = worker.status.gpu_devices[:4]
    model = make_model(
        backend=BackendEnum.VLLM,
        backend_parameters=['--data-parallel-hybrid-lb', '--tp=2', '--dp=4', '--dpl=2'],
    )
    selector = VLLMResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    selector._set_gpu_memory_utilization()
    with (
        patch.object(selector, '_init_model_parameters', new=AsyncMock()),
        patch(
            'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram',
            new=AsyncMock(return_value=1),
        ),
    ):
        assert await selector.select_candidates([worker]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lb_flag",
    [
        None,
        "--data-parallel-external-lb",
        "--data-parallel-hybrid-lb",
        "--data-parallel-multi-port-external-lb",
    ],
    ids=["internal", "external", "hybrid", "multi-port-external"],
)
async def test_vllm_gpu_count_shortfall_across_lb_modes(distributed_selector, lb_flag):
    worker = linux_nvidia_22_H100_80gx8()
    worker.status.gpu_devices = worker.status.gpu_devices[:2]
    parameters = ["--data-parallel-size", "2"]
    if lb_flag:
        parameters.append(lb_flag)
    model = make_model(
        backend=BackendEnum.VLLM,
        run_command="vllm serve {{model_path}} --tensor-parallel-size=2",
        backend_parameters=parameters,
        distributed_inference_across_workers=False,
    )
    selector = distributed_selector(model, [])

    assert await selector.select_candidates([worker]) == []
    messages = "\n".join(selector.get_messages())
    assert "requires 4 GPUs per replica (TP=2, DP=2) on a single worker" in messages
    assert "no matching worker provides more than 2 eligible GPUs" in messages
    assert "The model requires approximately" in messages
    assert "--gpu-memory-utilization=0.9" in messages
    assert "GPUSTACK_MANUAL_DP" not in messages
    assert "requires 4 GPUs" not in "\n".join(selector.get_notes())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "distributed,inventory",
    [
        (False, "no matching worker provides more than 2 eligible GPUs"),
        (True, "the matching workers provide only 4 eligible GPUs"),
    ],
)
async def test_vllm_gpu_count_includes_context_parallelism(
    distributed_selector, distributed, inventory
):
    workers = [linux_nvidia_22_H100_80gx8(), linux_nvidia_23_H100_80gx8()]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:2]
    model = make_model(
        backend=BackendEnum.VLLM,
        backend_parameters=["--tp=2", "--pp=1", "--dp=2", "--pcp=2"],
        distributed_inference_across_workers=distributed,
    )
    selector = distributed_selector(model, [])

    assert await selector.select_candidates(workers) == []
    messages = "\n".join(selector.get_messages())
    assert "requires 8 GPUs per replica (TP=2, PP=1, DP=2, PCP=2)" in messages
    assert inventory in messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inventory,parameters,primary_index",
    [("0 eligible GPUs", [], 99), ("1 eligible GPU", ["--tp=2"], 0)],
)
@pytest.mark.parametrize(
    "empty_status", [None, WorkerStatus(), WorkerStatus(gpu_devices=[])]
)
async def test_vllm_gpu_count_uses_reported_manual_pins(
    distributed_selector, inventory, parameters, primary_index, empty_status
):
    primary = linux_nvidia_22_H100_80gx8()
    follower = linux_nvidia_23_H100_80gx8()
    follower.status = empty_status
    model = make_model(
        2,
        [f"{primary.name}:cuda:{primary_index}", f"{follower.name}:cuda:0"],
        backend=BackendEnum.VLLM,
        backend_parameters=parameters,
    )
    selector = distributed_selector(model, [])

    assert await selector.select_candidates([primary, follower]) == []
    messages = "\n".join(selector.get_messages())
    assert "requires 2 GPUs per replica" in messages
    assert (
        f"the matching workers provide only {inventory} in the selected pool"
        in messages
    )
    assert ("TP=2" if parameters else "gpus_per_replica=2") in messages
    assert f"Selected workers reporting no GPUs: {follower.name}" in messages
    assert "--gpu-memory-utilization=0.9" in messages


@pytest.mark.asyncio
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('cards_per_worker', [4, 8])
@pytest.mark.parametrize(
    'mode', [None, 'vllm-mooncake', 'vllm-ascend-mooncake', 'vllm-nixl']
)
async def test_external_pd_transport_checks_candidate_rank_locality(
    config, manual, cards_per_worker, mode
):
    from gpustack.schemas.models import DisaggregationSpec

    workers = [
        linux_nvidia_22_H100_80gx8(),
        linux_nvidia_23_H100_80gx8(),
        linux_nvidia_24_H100_80gx8(),
        linux_nvidia_25_H100_80gx8(),
    ][: 16 // cards_per_worker]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:cards_per_worker]
    ids = [
        f'{worker.name}:cuda:{gpu.index}'
        for worker in workers
        for gpu in worker.status.gpu_devices
    ]
    model = make_model(
        16,
        ids if manual else None,
        backend=BackendEnum.VLLM,
        backend_parameters=['--data-parallel-external-lb', '--dp=2', '--tp=8'],
        disaggregation=DisaggregationSpec(mode=mode) if mode else None,
    )
    selector = VLLMResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    selector._set_gpu_memory_utilization()
    with (
        patch.object(selector, '_init_model_parameters', new=AsyncMock()),
        patch(
            'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram',
            new=AsyncMock(return_value=1),
        ),
    ):
        candidates = await selector.select_candidates(workers)
    assert bool(candidates) is (mode != 'vllm-mooncake' or cards_per_worker == 8)


@pytest.mark.asyncio
async def test_hybrid_offer_capacity_reserves_every_node_of_each_global_group(config):
    from gpustack.scheduler.offer_slot import count_offer_slots

    workers = [
        linux_nvidia_22_H100_80gx8(),
        linux_nvidia_23_H100_80gx8(),
        linux_nvidia_24_H100_80gx8(),
        linux_nvidia_25_H100_80gx8(),
    ]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:4]
    model = make_model(
        backend=BackendEnum.VLLM,
        backend_parameters=['--data-parallel-hybrid-lb', '--tp=2', '--dp=4', '--dpl=2'],
    )

    def factory(instances):
        selector = VLLMResourceFitSelector(
            config, model, instances, resource_view=ResourceView(instances)
        )
        selector._set_gpu_memory_utilization()
        return selector

    with (
        patch.object(
            VLLMResourceFitSelector, '_init_model_parameters', new=AsyncMock()
        ),
        patch(
            'gpustack.policies.candidate_selectors.vllm_resource_fit_selector.estimate_model_vram',
            new=AsyncMock(return_value=1),
        ),
    ):
        result = await count_offer_slots(factory, workers, [], limit=3)
    assert result.unavailable is None
    assert result.slots == 2
    assert [candidate.worker.id for candidate in result.placements] == [22, 24]
    assert [
        candidate.subordinate_workers[0].worker_id for candidate in result.placements
    ] == [23, 25]
    assert result.claim.vram == 8 * int(
        workers[0].status.gpu_devices[0].memory.total * 0.9
    )


async def _select_tp2_candidates(config, model, worker, claimed):
    mis = [
        new_model_instance(
            9,
            "other-0",
            2,
            worker_id=worker.id,
            gpu_indexes=list(claimed),
            computed_resource_claim=ComputedResourceClaim(vram=claimed, ram=0),
        )
    ]
    selector = VLLMResourceFitSelector(
        config, model, mis, resource_view=ResourceView(mis)
    )
    pretrained = PretrainedConfig(
        num_hidden_layers=2, num_attention_heads=8, hidden_size=64
    )

    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=pretrained),
        ),
        patch("gpustack.policies.utils.get_model_weight_size", return_value=1024**3),
    ):
        return await selector.select_candidates([worker])


# Each card has exactly the reservation free, `int(total * utilization)`
# bytes, after another instance's claim. On these cards `total * 0.92` is
# not a whole number of bytes, so the reservation is rounded down.
@pytest.mark.parametrize("utilization", [1.0, 0.5, 0.92])
@pytest.mark.asyncio
async def test_multi_gpu_placement_accepts_cards_exactly_at_the_utilization(
    config, utilization
):
    worker = linux_nvidia_19_4090_24gx2()
    claimed = {
        gpu.index: gpu.memory.total - int(gpu.memory.total * utilization)
        for gpu in worker.status.gpu_devices
    }
    model = new_model(
        1,
        "exact-utilization",
        huggingface_repo_id="test/exact-utilization",
        backend=BackendEnum.VLLM.value,
        cpu_offloading=False,
        backend_parameters=[
            "--tensor-parallel-size=2",
            f"--gpu-memory-utilization={utilization}",
        ],
    )

    candidates = await _select_tp2_candidates(config, model, worker, claimed)

    assert [sorted(c.gpu_indexes) for c in candidates] == [[0, 1]]


@pytest.mark.asyncio
async def test_multi_gpu_placement_rejects_full_card_for_embedding_model(config):
    # Embedding models run without a GPU memory utilization, so a card with
    # nothing left cannot host a tensor-parallel shard.
    worker = linux_nvidia_19_4090_24gx2()
    claimed = {1: worker.status.gpu_devices[1].memory.total}
    model = new_model(
        1,
        "embedding",
        huggingface_repo_id="test/embedding",
        backend=BackendEnum.VLLM.value,
        cpu_offloading=False,
        categories=[CategoryEnum.EMBEDDING],
        backend_parameters=["--tensor-parallel-size=2"],
    )

    candidates = await _select_tp2_candidates(config, model, worker, claimed)

    assert candidates == []
