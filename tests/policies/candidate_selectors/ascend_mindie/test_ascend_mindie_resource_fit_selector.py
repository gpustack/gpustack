from gpustack.policies.resource_view import ResourceView
import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from transformers import PretrainedConfig

from tests.utils.model import new_model
from gpustack.policies.candidate_selectors import (
    AscendMindIEResourceFitSelector,
    base_candidate_selector,
)
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    RequestEstimateUsage,
)
from gpustack.scheduler.offer_slot import count_offer_slots
from gpustack.schemas.models import (
    BackendEnum,
    LoraListEntry,
    ModelInstance,
    ComputedResourceClaim,
    ModelInstanceSubordinateWorker,
    GPUSelector,
    SourceEnum,
)
from gpustack.validation.scheduler import EngineCompatibilityError
from gpustack.worker.backends.ascend_mindie import AscendMindIEParameters
from tests.fixtures.workers.fixtures import (
    linux_ascend_1_910b_64gx8,
    linux_ascend_2_910b_64gx8,
    linux_ascend_3_910b_64gx8,
    linux_ascend_4_910b_64gx8,
)
from tests.utils.scheduler import compare_candidates


@pytest.mark.parametrize("distributed, available", [(False, 1), (True, 2)])
@pytest.mark.parametrize(
    "parameters, parallelism",
    [
        (["--tensor-parallel-size=1", "--pipeline-parallel-size=4"], "TP=1, PP=4"),
        (["--tensor-parallel-size=2", "--data-parallel-size=2"], "TP=2, DP=2"),
        (["--tensor-parallel-size=2", "--context-parallel-size=2"], "TP=2, CP=2"),
        (
            ["--moe-tensor-parallel-size=2", "--moe-expert-parallel-size=2"],
            "MoE TP=2, MoE EP=2",
        ),
    ],
)
@pytest.mark.asyncio
async def test_automatic_mindie_reports_gpu_count_shortfall(
    config, distributed, available, parameters, parallelism
):
    workers = [
        linux_ascend_1_910b_64gx8(return_device=1),
        linux_ascend_2_910b_64gx8(return_device=1),
    ]
    model = new_model(
        1,
        "mindie-automatic-gpu-count",
        huggingface_repo_id="test/mindie",
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=parameters,
        distributed_inference_across_workers=distributed,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 << 30)},
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=PretrainedConfig(num_attention_heads=16)),
    ):
        assert await selector.select_candidates(workers) == []

    [shortfall] = set(selector.get_messages()) - set(selector.get_notes())
    assert "requires 4 GPUs" in shortfall
    assert f"({parallelism})" in shortfall
    assert f"{available} eligible GPU" in shortfall
    assert "4.0 GiB VRAM" in "\n".join(selector.get_notes())


@pytest.mark.parametrize("manual", [False, True], ids=["auto", "manual"])
@pytest.mark.asyncio
async def test_mindie_reports_missing_devices(config, manual):
    worker = linux_ascend_1_910b_64gx8(return_device=1)
    empty_worker = linux_ascend_2_910b_64gx8()
    empty_worker.status = None
    if not manual:
        worker.status.gpu_devices[0].type = "cuda"
    workers = [worker, empty_worker]
    model = new_model(
        1,
        "mindie-missing-devices",
        huggingface_repo_id="test/mindie",
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=["--tensor-parallel-size=1", "--pipeline-parallel-size=2"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(4 << 30)},
        gpu_selector=(
            GPUSelector(
                gpu_ids=[f"{worker.name}:cann:0", f"{empty_worker.name}:cann:0"],
                gpus_per_replica=2,
            )
            if manual
            else None
        ),
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=PretrainedConfig(num_attention_heads=16)),
    ):
        assert await selector.select_candidates(workers) == []

    messages = "\n".join(selector.get_messages())
    assert "requires 2 GPUs" in messages
    assert "(TP=1, PP=2)" in messages
    assert "4.0 GiB VRAM" in messages
    assert "VRAM allocatable" in messages
    if manual:
        assert "provide only 1 eligible GPU" in messages
        assert f"Selected workers reporting no GPUs: {empty_worker.name}." in messages
    else:
        assert "provide only 0 eligible GPUs" in messages


@pytest.mark.asyncio
async def test_mindie_manual_multi_worker_overcommit_has_no_gpu_shortfall(config):
    workers = [
        linux_ascend_1_910b_64gx8(return_device=1),
        linux_ascend_2_910b_64gx8(return_device=1),
    ]
    model = new_model(
        1,
        "mindie-manual-overcommit",
        replicas=2,
        huggingface_repo_id="test/mindie",
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=["--tensor-parallel-size=1", "--pipeline-parallel-size=2"],
        distributed_inference_across_workers=False,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(160 << 30)},
        gpu_selector=GPUSelector(
            gpu_ids=[f"{worker.name}:cann:0" for worker in workers],
            gpus_per_replica=2,
        ),
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=PretrainedConfig(num_attention_heads=16)),
    ):
        assert await selector.select_candidates(workers) == []

    messages = "\n".join(selector.get_messages())
    assert "160.0 GiB VRAM" in messages
    assert "Found 1 candidate, manual scheduling for multi-replica" in messages
    assert "does not allow overcommit" in messages
    assert "requires 2 GPUs" not in messages


@pytest.mark.parametrize(
    "parameters,mode,error,message",
    [
        (
            ["--tensor-parallel-size=3"],
            "strict",
            EngineCompatibilityError,
            "power of 2",
        ),
        ([], "strict", EngineCompatibilityError, "power of 2"),
        (["--tensor-parallel-size=bad"], "strict", ValueError, "invalid int"),
        (["--npu-memory-fraction=2"], "warn", ValueError, "npu-memory-fraction"),
        (["--kv-pool-config=bad"], "warn", ValueError, "valid JSON"),
    ],
)
@pytest.mark.asyncio
async def test_only_waivable_arguments_raise_compatibility_errors(
    config, parameters, mode, error, message
):
    model = new_model(
        1,
        "mindie-validation",
        huggingface_repo_id="test/mindie",
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=parameters,
        gpu_selector=GPUSelector(label_selector={"pool": "test"}, gpus_per_replica=3),
        scheduler_validation=mode,
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    with (
        patch.object(
            base_candidate_selector,
            "get_pretrained_config_with_workers",
            new=AsyncMock(return_value=PretrainedConfig(num_attention_heads=16)),
        ),
        pytest.raises(error, match=message) as exc,
    ):
        await selector.select_candidates([])
    assert exc.type is error


@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
@pytest.mark.parametrize("tensor_parallel_size,expected", [(4, True), (8, False)])
@pytest.mark.asyncio
async def test_heterogeneous_heads_parallelism(
    config, pipeline_parallel_size, tensor_parallel_size, expected
):
    model = new_model(
        1,
        "heterogeneous-heads",
        huggingface_repo_id="test/heterogeneous",
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=[
            "--tensor-parallel-size",
            str(tensor_parallel_size),
            "--pipeline-parallel-size",
            str(pipeline_parallel_size),
        ],
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(
        num_hidden_layers=2,
        num_attention_heads=12,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=32772,
        per_layer_config={1: {"num_attention_heads": 16}},
    )
    with patch(
        "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
        new=AsyncMock(return_value=pretrained),
    ):
        await selector._init_model_parameters([])

    assert await selector._validate_parallelized() is expected
    if not expected:
        assert len(selector.get_messages()) == 1
        assert "attention heads (12)" in selector.get_messages()[0]


@pytest.mark.asyncio
async def test_heterogeneous_heads_reject_invalid_manual_candidate(config):
    worker = linux_ascend_1_910b_64gx8()
    model = new_model(
        1,
        "heterogeneous-manual",
        huggingface_repo_id="test/heterogeneous",
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=["--tensor-parallel-size", "8"],
        gpu_selector=GPUSelector(
            gpu_ids=[f"{worker.name}:cann:{i}" for i in range(8)],
            gpus_per_replica=8,
        ),
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(
        num_hidden_layers=2,
        num_attention_heads=12,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=32768,
        per_layer_config={1: {"num_attention_heads": 16}},
    )
    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=pretrained),
        ),
        patch(
            "gpustack.policies.candidate_selectors.ascend_mindie_resource_fit_selector.get_model_weight_size",
            return_value=0,
        ),
    ):
        assert await selector.select_candidates([worker]) == []

    assert "attention heads (12)" in selector.get_messages()[0]


@pytest.mark.asyncio
async def test_manual_mindie_replicas_use_disjoint_worker_pairs(config):
    workers = [
        linux_ascend_1_910b_64gx8(),
        linux_ascend_2_910b_64gx8(),
        linux_ascend_3_910b_64gx8(),
        linux_ascend_4_910b_64gx8(),
    ]
    model = new_model(
        1,
        "mindie-tp16",
        replicas=2,
        huggingface_repo_id="test/mindie",
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=["--tensor-parallel-size=16", "--npu-memory-fraction=0.8"],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(16 << 30)},
        gpu_selector=GPUSelector(
            gpu_ids=[
                f"{worker.name}:cann:{index}"
                for worker in workers
                for index in range(8)
            ],
            gpus_per_replica=16,
        ),
    )

    def selector(instances):
        return AscendMindIEResourceFitSelector(
            config, model, instances, resource_view=ResourceView(instances)
        )

    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=PretrainedConfig(num_attention_heads=32)),
    ):
        offer = await count_offer_slots(selector, workers, [], limit=2)

    assert offer.unavailable is None
    assert offer.slots == 2, offer.notes
    for candidate, pair in zip(offer.placements, (workers[:2], workers[2:])):
        [subordinate] = candidate.subordinate_workers
        assert {candidate.worker.id, subordinate.worker_id} == {
            worker.id for worker in pair
        }
        assert candidate.gpu_indexes == subordinate.gpu_indexes == list(range(8))


@pytest.mark.parametrize("layer_head_dim", [128, 256])
@pytest.mark.parametrize("kv_quant_type", [None, "c8"])
@pytest.mark.parametrize("optional_defaults", [False, True])
@pytest.mark.asyncio
async def test_heterogeneous_kv_estimate_covers_all_layers(
    config, layer_head_dim, kv_quant_type, optional_defaults
):
    model = new_model(
        1,
        "heterogeneous-kv",
        huggingface_repo_id="test/heterogeneous",
        backend=BackendEnum.ASCEND_MINDIE,
        backend_parameters=["--max-batch-size", "1"],
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(
        num_hidden_layers=2,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=None if optional_defaults else 16,
        head_dim=None if optional_defaults else 128,
        max_position_embeddings=8192,
        quantization_config={"kv_quant_type": kv_quant_type},
        per_layer_config={
            1: {
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": layer_head_dim,
            }
        },
    )
    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=pretrained),
        ),
        patch(
            "gpustack.policies.candidate_selectors.ascend_mindie_resource_fit_selector.get_model_weight_size",
            return_value=0,
        ),
    ):
        await selector._init_model_parameters([])
        usage = await selector._estimate_usage([])

    cache_type_size = 1 if kv_quant_type == "c8" else 2
    kv_bytes = 2 * (16 * 128 + 8 * layer_head_dim) * 8192 * cache_type_size
    assert usage.vram - 3 * 1024**3 >= kv_bytes


@pytest.mark.asyncio
async def test_auto_single_worker_candidate_has_gpu_type(config):
    model = new_model(
        id=1,
        name="auto_single_worker_gpu_type",
        replicas=1,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        cpu_offloading=False,
        backend=BackendEnum.ASCEND_MINDIE.value,
    )
    worker = linux_ascend_1_910b_64gx8(return_device=1)
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    selector._serving_params.world_size = 1
    selector._serving_params.npu_memory_fraction = 0.5

    request_usage = RequestEstimateUsage(ram=512 * 1024**2, vram=1)
    selected_devices = {
        worker.status.gpu_devices[0].index: worker.status.gpu_devices[0]
    }
    candidates = await selector._select_single_worker(
        {worker: selected_devices},
        request_usage,
    )

    assert len(candidates) > 0
    assert candidates[0].gpu_type == "cann"


def expected_candidate(
    worker_id, worker_name, gpu_indexes, vram, subworkers=None, ram=None
):
    candidate = {
        "worker_id": worker_id,
        "worker_name": worker_name,
        "gpu_indexes": gpu_indexes,
        "is_unified_memory": False,
        "vram": vram,
        "subordinate_workers": subworkers or [],
    }
    if ram is not None:
        candidate["ram"] = ram
    return candidate


@pytest.mark.parametrize(
    "m, expected",
    [
        # Manual single worker selection.
        # Check point:
        # - Unavailable workers.
        (
            new_model(
                id=1,
                name="manual_single_worker_selection",
                replicas=1,
                model_scope_model_id="Qwen/Qwen3-4B",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_2:cann:0",
                        "ascend_4:cann:0",  # Unavailable worker.
                    ],
                    gpus_per_replica=2,
                ),
                backend_parameters=[
                    "--trust-remote-code",
                ],
            ),
            [],
        ),
        # Manual single worker selection 2.
        # Check point:
        # - Unavailable devices.
        (
            new_model(
                id=1,
                name="manual_single_worker_selection_2",
                replicas=1,
                model_scope_model_id="Qwen/Qwen3-4B",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_2:cann:0",
                        "ascend_3:cann:0",  # Unavailable device.
                    ],
                    gpus_per_replica=2,
                ),
                backend_parameters=[
                    "--trust-remote-code",
                ],
            ),
            [],
        ),
        # Automatic single worker selection.
        # Check point:
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - There are two candidates be selected.
        (
            new_model(
                id=1,
                name="automatic_single_worker_selection",
                replicas=1,
                model_scope_model_id="Qwen/Qwen3-4B",
                cpu_offloading=False,
                backend_parameters=[
                    "--trust-remote-code",
                ],
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_type": "cann",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.39"],
                    "ram": 536870912,
                    "vram": {0: 54975581388},
                },
                {
                    "worker_id": 3,
                    "worker_name": "ascend_2",
                    "gpu_type": "cann",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.41"],
                    "ram": 536870912,
                    "vram": {0: 54975581388},
                },
            ],
        ),
        # Semi-automatic multi-workers selection.
        # Check point:
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - Specify tensor parallel size to enforce the selection of multi-devices.
        # - There are two candidates be selected.
        (
            new_model(
                id=1,
                name="semi_automatic_multi_workers_selection",
                replicas=1,
                model_scope_model_id="Qwen/Qwen3-4B",
                cpu_offloading=False,
                backend_parameters=[
                    "--tensor-parallel-size=2",
                    "--trust-remote-code",
                ],
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.39"],
                    "ram": 536870912,
                    "vram": {0: 54975581388},
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=1,
                            gpu_indexes=[0],
                            gpu_addresses=["29.17.48.41"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={0: 54975581388},
                            ),
                        )
                    ],
                }
            ],
        ),
        # Semi-automatic multi-workers selection 2.
        # Check point:
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - Specify tensor parallel size to exceeds all available devices count.
        # - There are no candidates be selected.
        (
            new_model(
                id=1,
                name="semi_automatic_multi_workers_selection_2",
                replicas=1,
                model_scope_model_id="Qwen/Qwen3-4B",
                cpu_offloading=False,
                backend_parameters=[
                    "--tensor-parallel-size=4",
                    "--trust-remote-code",
                ],
            ),
            [],
        ),
        # Semi-automatic multi-workers selection 3.
        # Check point:
        # - All devices of 2nd worker have allocated 40%,
        #   specify NPU memory fraction to satisfy the selection.
        # - Specify pipeline parallel size to select available devices count.
        (
            new_model(
                id=1,
                name="semi_automatic_multi_workers_selection_3",
                replicas=1,
                model_scope_model_id="Qwen/Qwen3-4B",
                cpu_offloading=False,
                backend_parameters=[
                    "--npu-memory-fraction=0.5",
                    "--pipeline-parallel-size=3",
                    "--trust-remote-code",
                ],
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.39"],
                    "ram": 536870912,
                    "vram": {0: 34359738368},
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=1,
                            gpu_indexes=[0],
                            gpu_addresses=["29.17.48.41"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={0: 34359738368},
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.2",
                            total_gpus=1,
                            gpu_indexes=[0],
                            gpu_addresses=["29.17.48.42"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={0: 34359738368},
                            ),
                        ),
                    ],
                }
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_3x_64gx1_1x_64gx0(config, m, expected):
    def adjust_memory(worker):
        # Adjust the memory utilization of the 2nd worker to 40%.
        if worker.id == 2:
            for dev in worker.status.gpu_devices:
                dev.memory.utilization_rate = 40.0
                dev.memory.used = 24758800785
                dev.memory.allocated = 21474836480

    workers = [
        linux_ascend_1_910b_64gx8(return_device=1),
        linux_ascend_2_910b_64gx8(return_device=1, callback=adjust_memory),
        linux_ascend_3_910b_64gx8(return_device=1),
        linux_ascend_4_910b_64gx8(return_device=0),  # No devices.
    ]
    model_instances = [
        ModelInstance(
            id=worker.id * 10 + gpu.index,
            worker_id=worker.id,
            gpu_indexes=[gpu.index],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu.index: gpu.memory.allocated}
            ),
        )
        for worker in workers
        for gpu in worker.status.gpu_devices
        if gpu.memory.allocated
    ]

    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, m, model_instances, resource_view=ResourceView(model_instances)
    )

    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=_MOCK_PRETRAINED_QWEN3_4B),
        ),
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=model_instances,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        actual = await resource_fit_selector.select_candidates(workers)
        compare_candidates(actual, expected)


@pytest.mark.parametrize(
    "m, expected",
    [
        # Automatic multi-workers selection.
        # Check point:
        # - Although 1st and 2nd workers have total 8 devices,
        #   [0, 2] devices on 1st worker have allocated 60%,
        #   [0, 2] devices on 2nd worker have allocated 40%,
        #   Therefore, 4 workers should be selected to provide 8 devices.
        (
            new_model(
                id=1,
                name="automatic_multi_workers_selection_3",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen2.5-72B-Instruct",
                cpu_offloading=False,
                backend_parameters=[
                    "--max-seq-len=32768",
                    "--npu-memory-fraction=0.5",
                    "--trust-remote-code",
                ],
            ),
            [
                {
                    "worker_id": 3,
                    "worker_name": "ascend_2",
                    "gpu_indexes": [0, 1],
                    "gpu_addresses": ["29.17.48.41", "29.17.57.32"],
                    "ram": 536870912,
                    "vram": {0: 34359738368, 1: 34359738368},
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=4,
                            worker_ip="192.168.50.6",
                            total_gpus=2,
                            gpu_indexes=[0, 1],
                            gpu_addresses=["29.18.48.41", "29.18.57.33"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={0: 34359738368, 1: 34359738368},
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=1,
                            worker_ip="192.168.50.3",
                            total_gpus=4,
                            gpu_indexes=[1, 3],
                            gpu_addresses=["29.17.57.31", "29.17.48.40"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={1: 34359738368, 3: 34359738368},
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.2",
                            total_gpus=4,
                            gpu_indexes=[1, 3],
                            gpu_addresses=["29.17.57.33", "29.17.48.42"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={1: 34359738368, 3: 34359738368},
                            ),
                        ),
                    ],
                },
            ],
        )
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_2x_64gx4_2x_64gx2(config, m, expected):
    def adjust_memory(worker):
        # Adjust the memory utilization of the 1st and 2nd workers.
        # The 0th and 2nd devices of 1st worker have allocated 60%,
        # while the 0th and 2nd devices of 2nd worker have allocated 40%.
        if worker.id == 1:
            for dev in worker.status.gpu_devices:
                if dev.index in [0, 2]:
                    dev.memory.utilization_rate = 60.0
                    dev.memory.used = 44667659879
                    dev.memory.allocated = 41231686042
        elif worker.id == 2:
            for dev in worker.status.gpu_devices:
                if dev.index in [0, 2]:
                    dev.memory.utilization_rate = 40.0
                    dev.memory.used = 309847529063
                    dev.memory.allocated = 27487790695

    workers = [
        linux_ascend_1_910b_64gx8(return_device=4, callback=adjust_memory),
        linux_ascend_2_910b_64gx8(return_device=4, callback=adjust_memory),
        linux_ascend_3_910b_64gx8(return_device=2),
        linux_ascend_4_910b_64gx8(return_device=2),
    ]
    model_instances = [
        ModelInstance(
            id=worker.id * 10 + gpu.index,
            worker_id=worker.id,
            gpu_indexes=[gpu.index],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu.index: gpu.memory.allocated}
            ),
        )
        for worker in workers
        for gpu in worker.status.gpu_devices
        if gpu.memory.allocated
    ]

    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, m, model_instances, resource_view=ResourceView(model_instances)
    )
    with (
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=model_instances,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        actual = await resource_fit_selector.select_candidates(workers)
        compare_candidates(actual, expected)


@pytest.mark.parametrize(
    "m, expected",
    [
        # Automatic single worker selection.
        # Check point:
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - There are two candidates be selected
        (
            new_model(
                id=1,
                name="automatic_single_worker_selection",
                replicas=1,
                model_scope_model_id="Qwen/Qwen3-4B",
                cpu_offloading=False,
                backend_parameters=[
                    "--trust-remote-code",
                ],
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_type": "cann",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.39"],
                    "ram": 536870912,
                    "vram": {0: 54975581388},
                },
                {
                    "worker_id": 3,
                    "worker_name": "ascend_2",
                    "gpu_type": "cann",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.41"],
                    "ram": 536870912,
                    "vram": {0: 54975581388},
                },
            ],
        ),
        # Semi-automatic multi-workers selection.
        # Check point:
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - Specify tensor parallel size to enforce the selection of multi-devices.
        (
            new_model(
                id=1,
                name="semi_automatic_multi_workers_selection",
                replicas=1,
                model_scope_model_id="Qwen/Qwen3-4B",
                cpu_offloading=False,
                backend_parameters=[
                    "--tensor-parallel-size=4",
                    "--trust-remote-code",
                ],
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [0, 1],
                    "gpu_addresses": ["29.17.48.39", "29.17.57.31"],
                    "ram": 536870912,
                    "vram": {0: 54975581388, 1: 54975581388},
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=2,
                            gpu_indexes=[0, 1],
                            gpu_addresses=["29.17.48.41", "29.17.57.32"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={0: 54975581388, 1: 54975581388},
                            ),
                        )
                    ],
                }
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_3x_64gx2(config, m, expected):
    def adjust_memory(worker):
        # Adjust the memory utilization of the 2nd worker to 40%.
        if worker.id == 2:
            for dev in worker.status.gpu_devices:
                dev.memory.utilization_rate = 40.0
                dev.memory.used = 24758800785
                dev.memory.allocated = 21474836480

    workers = [
        linux_ascend_1_910b_64gx8(return_device=2),
        linux_ascend_2_910b_64gx8(return_device=2, callback=adjust_memory),
        linux_ascend_3_910b_64gx8(return_device=2),
    ]
    model_instances = [
        ModelInstance(
            id=worker.id * 10 + gpu.index,
            worker_id=worker.id,
            gpu_indexes=[gpu.index],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu.index: gpu.memory.allocated}
            ),
        )
        for worker in workers
        for gpu in worker.status.gpu_devices
        if gpu.memory.allocated
    ]

    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, m, model_instances, resource_view=ResourceView(model_instances)
    )

    with (
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=model_instances,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        actual = await resource_fit_selector.select_candidates(workers)
        compare_candidates(actual, expected)


@pytest.mark.parametrize(
    "m, expected",
    [
        # Manual single worker selection.
        # Check point:
        # - Specify GPU selector to enforce the selection of single worker.
        (
            new_model(
                id=1,
                name="manual_single_worker_selection",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen3-8B",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_2:cann:0",
                    ],
                    gpus_per_replica=1,
                ),
                backend_parameters=[
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 3,
                    "worker_name": "ascend_2",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.41"],
                    "ram": 536870912,
                    "vram": {0: 54975581388},
                },
            ],
        ),
        # Manual single worker selection.
        # Check point:
        # - The 0th device of 1st worker has allocated 15%,
        #   specify NPU memory fraction to satisfy the selection.
        (
            new_model(
                id=1,
                name="manual_single_worker_selection",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen3-14B",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:0",
                        "ascend_0:cann:1",
                    ],
                    gpus_per_replica=2,
                ),
                backend_parameters=[
                    "--npu-memory-fraction=0.8",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1, 0],
                    "gpu_addresses": ["29.17.57.31", "29.17.48.39"],
                    "ram": 536870912,
                    "vram": {1: 54975581388, 0: 54975581388},
                },
            ],
        ),
        # Automatic single worker selection.
        # Check point:
        # - The 0th device of 1st worker has allocated 15%,
        #   it has sorted to the list end.
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - There are two candidates be selected.
        (
            new_model(
                id=1,
                name="automatic_single_worker_selection",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen3-8B",
                cpu_offloading=False,
                backend_parameters=[
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1],
                    "gpu_addresses": ["29.17.57.31"],
                    "ram": 536870912,
                    "vram": {1: 54975581388},
                },
                {
                    "worker_id": 3,
                    "worker_name": "ascend_2",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.41"],
                    "ram": 536870912,
                    "vram": {0: 54975581388},
                },
            ],
        ),
        # Semi-automatic single worker selection.
        # Check point:
        # - The 0th device of 1st worker has allocated 15%,
        #   it has sorted to the list end.
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - Specify tensor parallel size to enforce the selection of multi-devices.
        # - There are two candidates be selected.
        (
            new_model(
                id=1,
                name="semi_automatic_single_worker_selection",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen3-14B",
                cpu_offloading=False,
                backend_parameters=[
                    "--tensor-parallel-size=2",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1, 2],
                    "gpu_addresses": ["29.17.57.31", "29.17.51.57"],
                    "ram": 536870912,
                    "vram": {1: 54975581388, 2: 54975581388},
                },
                {
                    "worker_id": 3,
                    "worker_name": "ascend_2",
                    "gpu_indexes": [0, 1],
                    "gpu_addresses": ["29.17.48.41", "29.17.57.32"],
                    "ram": 536870912,
                    "vram": {0: 54975581388, 1: 54975581388},
                },
            ],
        ),
        # Semi-automatic single worker selection 2.
        # Check point:
        # - The 0th device of 1st worker has allocated 15%,
        #   it has sorted to the list end.
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - Specify data parallel size to enforce the selection of multi-devices.
        # - There are two candidates be selected.
        (
            new_model(
                id=1,
                name="semi_automatic_single_worker_selection_2",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen3-14B",
                cpu_offloading=False,
                backend_parameters=[
                    "--data-parallel-size=2",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1, 2],
                    "gpu_addresses": ["29.17.57.31", "29.17.51.57"],
                    "ram": 536870912,
                    "vram": {1: 54975581388, 2: 54975581388},
                },
                {
                    "worker_id": 3,
                    "worker_name": "ascend_2",
                    "gpu_indexes": [0, 1],
                    "gpu_addresses": ["29.17.48.41", "29.17.57.32"],
                    "ram": 536870912,
                    "vram": {0: 54975581388, 1: 54975581388},
                },
            ],
        ),
        # Manual multi-workers selection.
        # Check point:
        # - Specify GPU selector to enforce the selection of multi-workers with multiple devices.
        (
            new_model(
                id=1,
                name="manual_multi_workers_selection",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen3-32B",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:1",
                        "ascend_0:cann:2",
                        "ascend_2:cann:3",
                        "ascend_2:cann:4",
                    ],
                    gpus_per_replica=4,
                ),
                backend_parameters=[
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1, 2],
                    "gpu_addresses": ["29.17.57.31", "29.17.51.57"],
                    "ram": 536870912,
                    "vram": {1: 54975581388, 2: 54975581388},
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=2,
                            gpu_indexes=[3, 4],
                            gpu_addresses=["29.17.49.41", "29.17.45.216"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={3: 54975581388, 4: 54975581388},
                                vram_utilization=0.8,
                            ),
                        ),
                    ],
                }
            ],
        ),
        # Manual multi-workers selection 2.
        # Check point:
        # - The 0th device of 1st worker has allocated 15%,
        #   specify NPU memory fraction to satisfy the selection.
        (
            new_model(
                id=1,
                name="manual_multi_workers_selection_2",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen3-14B",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:0",
                        "ascend_2:cann:0",
                    ],
                    gpus_per_replica=2,
                ),
                backend_parameters=[
                    "--npu-memory-fraction=0.8",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [0],
                    "gpu_addresses": ["29.17.48.39"],
                    "ram": 536870912,
                    "vram": {0: 54975581388},
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=1,
                            gpu_indexes=[0],
                            gpu_addresses=["29.17.48.41"],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={0: 54975581388},
                                vram_utilization=0.8,
                            ),
                        ),
                    ],
                },
            ],
        ),
        # Manual multi-workers selection with gpus per replica 2.
        # Check point:
        # - Specify GPU selector to enforce the selection of multi-workers with multiple devices.
        (
            new_model(
                id=1,
                name="manual_multi_workers_select_with_gpus_per_replica_2",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen3-32B",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:1",
                        "ascend_0:cann:2",
                        "ascend_2:cann:3",
                        "ascend_2:cann:4",
                    ],
                    gpus_per_replica=2,
                ),
                backend_parameters=[
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1, 2],
                    "gpu_addresses": ["29.17.57.31", "29.17.51.57"],
                    "ram": 536870912,
                    "vram": {1: 54975581388, 2: 54975581388},
                },
                {
                    "worker_id": 3,
                    "worker_name": "ascend_2",
                    "gpu_indexes": [3, 4],
                    "gpu_addresses": ["29.17.49.41", "29.17.45.216"],
                    "ram": 536870912,
                    "vram": {3: 54975581388, 4: 54975581388},
                },
            ],
        ),
        # Automatic multi-workers selection.
        # Check point:
        # - The 0th device of 1st worker has allocated 15%,
        #   specify NPU memory fraction to satisfy the selection.
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        (
            new_model(
                id=1,
                name="automatic_multi_workers_selection",
                replicas=1,
                huggingface_repo_id="deepseek-ai/DeepSeek-V2-Chat",
                cpu_offloading=False,
                backend_parameters=[
                    "--npu-memory-fraction=0.8",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1, 2, 3, 4, 5, 6, 7, 0],
                    "gpu_addresses": [
                        "29.17.57.31",
                        "29.17.51.57",
                        "29.17.48.40",
                        "29.17.45.215",
                        "29.17.67.76",
                        "29.17.114.31",
                        "29.17.105.70",
                        "29.17.48.39",
                    ],
                    "ram": 536870912,
                    "vram": {
                        0: 54975581388,
                        1: 54975581388,
                        2: 54975581388,
                        3: 54975581388,
                        4: 54975581388,
                        5: 54975581388,
                        6: 54975581388,
                        7: 54975581388,
                    },
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                "29.17.48.41",
                                "29.17.57.32",
                                "29.17.51.78",
                                "29.17.49.41",
                                "29.17.45.216",
                                "29.17.67.77",
                                "29.17.114.32",
                                "29.17.105.71",
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 54975581388,
                                    1: 54975581388,
                                    2: 54975581388,
                                    3: 54975581388,
                                    4: 54975581388,
                                    5: 54975581388,
                                    6: 54975581388,
                                    7: 54975581388,
                                },
                            ),
                        )
                    ],
                }
            ],
        ),
        # Automatic multi-workers selection 2.
        # Check point:
        # - All 3 workers meet the 0.6 NPU memory fraction, and the first 2 workers
        #   already satisfy VRAM with a valid TP=16 width.
        (
            new_model(
                id=1,
                name="automatic_multi_workers_selection_2",
                replicas=1,
                huggingface_repo_id="deepseek-ai/DeepSeek-V2-Chat",
                cpu_offloading=False,
                backend_parameters=[
                    "--npu-memory-fraction=0.6",
                    "--trust-remote-code",
                ],
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1, 2, 3, 4, 5, 6, 7, 0],
                    "gpu_addresses": [
                        "29.17.57.31",
                        "29.17.51.57",
                        "29.17.48.40",
                        "29.17.45.215",
                        "29.17.67.76",
                        "29.17.114.31",
                        "29.17.105.70",
                        "29.17.48.39",
                    ],
                    "ram": 536870912,
                    "vram": {
                        0: 41231686041,
                        1: 41231686041,
                        2: 41231686041,
                        3: 41231686041,
                        4: 41231686041,
                        5: 41231686041,
                        6: 41231686041,
                        7: 41231686041,
                    },
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                "29.17.48.41",
                                "29.17.57.32",
                                "29.17.51.78",
                                "29.17.49.41",
                                "29.17.45.216",
                                "29.17.67.77",
                                "29.17.114.32",
                                "29.17.105.71",
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 41231686041,
                                    1: 41231686041,
                                    2: 41231686041,
                                    3: 41231686041,
                                    4: 41231686041,
                                    5: 41231686041,
                                    6: 41231686041,
                                    7: 41231686041,
                                },
                            ),
                        )
                    ],
                }
            ],
        ),
        # Automatic multi-workers selection 3.
        # Check point:
        # - The 0th device of 1st worker has allocated 15%,
        #   specify NPU memory fraction to satisfy the selection.
        # - All devices of 2nd worker have allocated 40%,
        #   it should not be selected.
        # - Quantization support.
        (
            new_model(
                id=1,
                name="automatic_multi_workers_selection_3",
                replicas=1,
                model_scope_model_id="vllm-ascend/DeepSeek-V3-W8A8",
                cpu_offloading=False,
                backend_parameters=[
                    "--npu-memory-fraction=0.8",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [1, 2, 3, 4, 5, 6, 7, 0],
                    "gpu_addresses": [
                        "29.17.57.31",
                        "29.17.51.57",
                        "29.17.48.40",
                        "29.17.45.215",
                        "29.17.67.76",
                        "29.17.114.31",
                        "29.17.105.70",
                        "29.17.48.39",
                    ],
                    "ram": 536870912,
                    "vram": {
                        0: 54975581388,
                        1: 54975581388,
                        2: 54975581388,
                        3: 54975581388,
                        4: 54975581388,
                        5: 54975581388,
                        6: 54975581388,
                        7: 54975581388,
                    },
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                "29.17.48.41",
                                "29.17.57.32",
                                "29.17.51.78",
                                "29.17.49.41",
                                "29.17.45.216",
                                "29.17.67.77",
                                "29.17.114.32",
                                "29.17.105.71",
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 54975581388,
                                    1: 54975581388,
                                    2: 54975581388,
                                    3: 54975581388,
                                    4: 54975581388,
                                    5: 54975581388,
                                    6: 54975581388,
                                    7: 54975581388,
                                },
                            ),
                        )
                    ],
                }
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_3x_64gx8(config, m, expected):
    def adjust_memory(worker):
        # Adjust the memory utilization of the 1st and 2nd workers.
        # The 0th device of 1st worker has allocated 15%,
        # while all devices of 2nd worker have allocated 40%.
        if worker.id == 1:
            worker.status.gpu_devices[0].memory.utilization_rate = 15.0
            worker.status.gpu_devices[0].memory.used = 13743895347
            worker.status.gpu_devices[0].memory.allocated = 10307921510
        elif worker.id == 2:
            for dev in worker.status.gpu_devices:
                dev.memory.utilization_rate = 40.0
                dev.memory.used = 24758800785
                dev.memory.allocated = 21474836480

    workers = [
        linux_ascend_1_910b_64gx8(callback=adjust_memory),
        linux_ascend_2_910b_64gx8(callback=adjust_memory),
        linux_ascend_3_910b_64gx8(),
    ]
    model_instances = [
        ModelInstance(
            id=worker.id * 10 + gpu.index,
            worker_id=worker.id,
            gpu_indexes=[gpu.index],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu.index: gpu.memory.allocated}
            ),
        )
        for worker in workers
        for gpu in worker.status.gpu_devices
        if gpu.memory.allocated
    ]

    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, m, model_instances, resource_view=ResourceView(model_instances)
    )

    with (
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=model_instances,
        ),
        patch(
            'gpustack.policies.candidate_selectors.base_candidate_selector.get_worker_model_instances',
            return_value=model_instances,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        actual = await resource_fit_selector.select_candidates(workers)
        compare_candidates(actual, expected)


@pytest.mark.parametrize(
    "m, expected",
    [
        # Manual multi-workers selection.
        (
            new_model(
                id=1,
                name="manual_multi_workers_selection",
                replicas=1,
                model_scope_model_id="deepseek-ai/DeepSeek-R1-0528",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:0",
                        "ascend_0:cann:1",
                        "ascend_0:cann:2",
                        "ascend_0:cann:3",
                        "ascend_0:cann:4",
                        "ascend_0:cann:5",
                        "ascend_0:cann:6",
                        "ascend_0:cann:7",
                        "ascend_1:cann:0",
                        "ascend_1:cann:1",
                        "ascend_1:cann:2",
                        "ascend_1:cann:3",
                        "ascend_1:cann:4",
                        "ascend_1:cann:5",
                        "ascend_1:cann:6",
                        "ascend_1:cann:7",
                        "ascend_2:cann:0",
                        "ascend_2:cann:1",
                        "ascend_2:cann:2",
                        "ascend_2:cann:3",
                        "ascend_2:cann:4",
                        "ascend_2:cann:5",
                        "ascend_2:cann:6",
                        "ascend_2:cann:7",
                        "ascend_3:cann:0",
                        "ascend_3:cann:1",
                        "ascend_3:cann:2",
                        "ascend_3:cann:3",
                        "ascend_3:cann:4",
                        "ascend_3:cann:5",
                        "ascend_3:cann:6",
                        "ascend_3:cann:7",
                    ],
                    gpus_per_replica=32,
                ),
                backend_parameters=[
                    "--npu-memory-fraction=0.95",
                    "--data-parallel-size=4",
                    "--tensor-parallel-size=8",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [0, 1, 2, 3, 4, 5, 6, 7],
                    "gpu_addresses": [
                        '29.17.48.39',
                        '29.17.57.31',
                        '29.17.51.57',
                        '29.17.48.40',
                        '29.17.45.215',
                        '29.17.67.76',
                        '29.17.114.31',
                        '29.17.105.70',
                    ],
                    "ram": 536870912,
                    "vram": {
                        0: 65283502899,
                        1: 65283502899,
                        2: 65283502899,
                        3: 65283502899,
                        4: 65283502899,
                        5: 65283502899,
                        6: 65283502899,
                        7: 65283502899,
                    },
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.2",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                '29.17.48.42',
                                '29.17.57.33',
                                '29.17.51.79',
                                '29.17.48.42',
                                '29.17.45.217',
                                '29.17.67.78',
                                '29.17.114.33',
                                '29.17.105.72',
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 65283502899,
                                    1: 65283502899,
                                    2: 65283502899,
                                    3: 65283502899,
                                    4: 65283502899,
                                    5: 65283502899,
                                    6: 65283502899,
                                    7: 65283502899,
                                },
                                vram_utilization=0.95,
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                '29.17.48.41',
                                '29.17.57.32',
                                '29.17.51.78',
                                '29.17.49.41',
                                '29.17.45.216',
                                '29.17.67.77',
                                '29.17.114.32',
                                '29.17.105.71',
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 65283502899,
                                    1: 65283502899,
                                    2: 65283502899,
                                    3: 65283502899,
                                    4: 65283502899,
                                    5: 65283502899,
                                    6: 65283502899,
                                    7: 65283502899,
                                },
                                vram_utilization=0.95,
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=4,
                            worker_ip="192.168.50.6",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                '29.18.48.41',
                                '29.18.57.33',
                                '29.18.51.78',
                                '29.18.48.41',
                                '29.18.45.216',
                                '29.18.67.77',
                                '29.18.114.32',
                                '29.18.105.71',
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 65283502899,
                                    1: 65283502899,
                                    2: 65283502899,
                                    3: 65283502899,
                                    4: 65283502899,
                                    5: 65283502899,
                                    6: 65283502899,
                                    7: 65283502899,
                                },
                                vram_utilization=0.95,
                            ),
                        ),
                    ],
                }
            ],
        ),
        # Manual multi-workers selection with 16 gpus per replica.
        (
            new_model(
                id=1,
                name="manual_multi_workers_selection_with_16_gpus_per_replica",
                replicas=1,
                model_scope_model_id="deepseek-ai/DeepSeek-R1-0528",
                cpu_offloading=False,
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:0",
                        "ascend_0:cann:1",
                        "ascend_0:cann:2",
                        "ascend_0:cann:3",
                        "ascend_0:cann:4",
                        "ascend_0:cann:5",
                        "ascend_0:cann:6",
                        "ascend_0:cann:7",
                        "ascend_1:cann:0",
                        "ascend_1:cann:1",
                        "ascend_1:cann:2",
                        "ascend_1:cann:3",
                        "ascend_1:cann:4",
                        "ascend_1:cann:5",
                        "ascend_1:cann:6",
                        "ascend_1:cann:7",
                        "ascend_2:cann:0",
                        "ascend_2:cann:1",
                        "ascend_2:cann:2",
                        "ascend_2:cann:3",
                        "ascend_2:cann:4",
                        "ascend_2:cann:5",
                        "ascend_2:cann:6",
                        "ascend_2:cann:7",
                        "ascend_3:cann:0",
                        "ascend_3:cann:1",
                        "ascend_3:cann:2",
                        "ascend_3:cann:3",
                        "ascend_3:cann:4",
                        "ascend_3:cann:5",
                        "ascend_3:cann:6",
                        "ascend_3:cann:7",
                    ],
                    gpus_per_replica=32,
                ),
                backend_parameters=[
                    "--npu-memory-fraction=0.95",
                    "--data-parallel-size=4",
                    "--tensor-parallel-size=8",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [0, 1, 2, 3, 4, 5, 6, 7],
                    "gpu_addresses": [
                        '29.17.48.39',
                        '29.17.57.31',
                        '29.17.51.57',
                        '29.17.48.40',
                        '29.17.45.215',
                        '29.17.67.76',
                        '29.17.114.31',
                        '29.17.105.70',
                    ],
                    "ram": 536870912,
                    "vram": {
                        0: 65283502899,
                        1: 65283502899,
                        2: 65283502899,
                        3: 65283502899,
                        4: 65283502899,
                        5: 65283502899,
                        6: 65283502899,
                        7: 65283502899,
                    },
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.2",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                '29.17.48.42',
                                '29.17.57.33',
                                '29.17.51.79',
                                '29.17.48.42',
                                '29.17.45.217',
                                '29.17.67.78',
                                '29.17.114.33',
                                '29.17.105.72',
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 65283502899,
                                    1: 65283502899,
                                    2: 65283502899,
                                    3: 65283502899,
                                    4: 65283502899,
                                    5: 65283502899,
                                    6: 65283502899,
                                    7: 65283502899,
                                },
                                vram_utilization=0.95,
                            ),
                        ),
                    ],
                }
            ],
        ),
        # Automatic multi-workers selection.
        (
            new_model(
                id=1,
                name="automatic_multi_workers_selection",
                replicas=1,
                model_scope_model_id="deepseek-ai/DeepSeek-R1-0528",
                cpu_offloading=False,
                backend_parameters=[
                    "--npu-memory-fraction=0.95",
                    "--data-parallel-size=4",
                    "--tensor-parallel-size=8",
                    "--trust-remote-code",
                ],
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                {
                    "worker_id": 1,
                    "worker_name": "ascend_0",
                    "gpu_indexes": [0, 1, 2, 3, 4, 5, 6, 7],
                    "gpu_addresses": [
                        '29.17.48.39',
                        '29.17.57.31',
                        '29.17.51.57',
                        '29.17.48.40',
                        '29.17.45.215',
                        '29.17.67.76',
                        '29.17.114.31',
                        '29.17.105.70',
                    ],
                    "ram": 536870912,
                    "vram": {
                        0: 65283502899,
                        1: 65283502899,
                        2: 65283502899,
                        3: 65283502899,
                        4: 65283502899,
                        5: 65283502899,
                        6: 65283502899,
                        7: 65283502899,
                    },
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.2",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                '29.17.48.42',
                                '29.17.57.33',
                                '29.17.51.79',
                                '29.17.48.42',
                                '29.17.45.217',
                                '29.17.67.78',
                                '29.17.114.33',
                                '29.17.105.72',
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 65283502899,
                                    1: 65283502899,
                                    2: 65283502899,
                                    3: 65283502899,
                                    4: 65283502899,
                                    5: 65283502899,
                                    6: 65283502899,
                                    7: 65283502899,
                                },
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=3,
                            worker_ip="192.168.50.4",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                '29.17.48.41',
                                '29.17.57.32',
                                '29.17.51.78',
                                '29.17.49.41',
                                '29.17.45.216',
                                '29.17.67.77',
                                '29.17.114.32',
                                '29.17.105.71',
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 65283502899,
                                    1: 65283502899,
                                    2: 65283502899,
                                    3: 65283502899,
                                    4: 65283502899,
                                    5: 65283502899,
                                    6: 65283502899,
                                    7: 65283502899,
                                },
                            ),
                        ),
                        ModelInstanceSubordinateWorker(
                            worker_id=4,
                            worker_ip="192.168.50.6",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                '29.18.48.41',
                                '29.18.57.33',
                                '29.18.51.78',
                                '29.18.48.41',
                                '29.18.45.216',
                                '29.18.67.77',
                                '29.18.114.32',
                                '29.18.105.71',
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                ram=536870912,
                                vram={
                                    0: 65283502899,
                                    1: 65283502899,
                                    2: 65283502899,
                                    3: 65283502899,
                                    4: 65283502899,
                                    5: 65283502899,
                                    6: 65283502899,
                                    7: 65283502899,
                                },
                            ),
                        ),
                    ],
                }
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_4x_64gx8(config, m, expected):
    workers = [
        linux_ascend_1_910b_64gx8(),
        linux_ascend_2_910b_64gx8(),
        linux_ascend_3_910b_64gx8(),
        linux_ascend_4_910b_64gx8(),
    ]
    model_instances = [
        ModelInstance(
            id=worker.id * 10 + gpu.index,
            worker_id=worker.id,
            gpu_indexes=[gpu.index],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu.index: gpu.memory.allocated}
            ),
        )
        for worker in workers
        for gpu in worker.status.gpu_devices
        if gpu.memory.allocated
    ]

    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, m, model_instances, resource_view=ResourceView(model_instances)
    )

    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=_MOCK_PRETRAINED_DEEPSEEK_R1_0528),
        ),
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=model_instances,
        ),
        patch(
            'gpustack.policies.candidate_selectors.base_candidate_selector.get_worker_model_instances',
            return_value=model_instances,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        actual = await resource_fit_selector.select_candidates(workers)
        compare_candidates(actual, expected)


@pytest.mark.parametrize(
    "index, m, expect_msg",
    [
        (
            1,
            new_model(
                id=1,
                name="automatic_multi_workers_selection_3",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen2.5-72B-Instruct",
                cpu_offloading=False,
                backend_parameters=[
                    "--max-seq-len=32768",
                    "--npu-memory-fraction=0.2",
                    "--trust-remote-code",
                ],
            ),
            [
                """- The model requires approximately 156.24 GiB VRAM and 0.5 GiB RAM.
- With --npu-memory-fraction=0.2, all GPUs combined need to provide at least 781.20 GiB of total VRAM and each GPU needs at least 20% of its total VRAM allocatable.
- The optimal combination ['ascend_0', 'ascend_1'] provides 102.4 GiB of allocatable VRAM.
- Cannot find a suitable worker combination to run the model in distributed mode. If you are confident that the resources are sufficient, you may manually schedule the model by selecting the workers and devices."""
            ],
        ),
        (
            2,
            new_model(
                id=1,
                name="automatic_multi_workers_selection_3",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen2.5-72B-Instruct",
                cpu_offloading=False,
                backend_parameters=[
                    "--max-seq-len=32768",
                    "--npu-memory-fraction=0.2",
                    "--trust-remote-code",
                ],
            ),
            [
                """- The model requires approximately 156.24 GiB VRAM and 0.5 GiB RAM.
- With --npu-memory-fraction=0.2, all GPUs combined need to provide at least 781.20 GiB of total VRAM and each GPU needs at least 20% of its total VRAM allocatable.
- The optimal combination ['ascend_2', 'ascend_3', 'ascend_1'] provides 76.8 GiB of allocatable VRAM. There are 1 worker that can provide 2 devices, as the workers in the combination, but some devices among them fail to meet requirements.
- Cannot find a suitable worker combination to run the model in distributed mode. If you are confident that the resources are sufficient, you may manually schedule the model by selecting the workers and devices."""
            ],
        ),
        (
            3,
            new_model(
                id=1,
                name="automatic_multi_workers_selection_3",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen2.5-72B-Instruct",
                cpu_offloading=False,
                backend_parameters=[
                    "--max-seq-len=32768",
                    "--npu-memory-fraction=0.2",
                    "--trust-remote-code",
                ],
                distributed_inference_across_workers=False,
            ),
            [
                """- The model requires approximately 156.24 GiB VRAM and 0.5 GiB RAM.
- With --npu-memory-fraction=0.2, all GPUs combined need to provide at least 781.20 GiB of total VRAM and each GPU needs at least 20% of its total VRAM allocatable.
- The largest available worker has 51.2 GiB allocatable VRAM, 4/4 of GPUs meet the VRAM utilization ratio, providing 10.24 GiB of allocatable VRAM."""
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_2x_64gx4_2x_64gx2_check_msg(
    config, index, m, expect_msg
):
    def adjust_memory(worker):
        # Adjust the memory utilization of the 1st and 2nd workers.
        # The 0th and 2nd devices of 1st worker have allocated 60%,
        # while the 0th and 2nd devices of 2nd worker have allocated 40%.
        if worker.id == 1:
            for dev in worker.status.gpu_devices:
                if dev.index in [0, 2]:
                    dev.memory.utilization_rate = 60.0
                    dev.memory.used = 44667659879
                    dev.memory.allocated = 41231686042
        elif worker.id == 2:
            for dev in worker.status.gpu_devices:
                if dev.index in [0, 2]:
                    dev.memory.utilization_rate = 40.0
                    dev.memory.used = 309847529063
                    dev.memory.allocated = 27487790695

    workers = [
        linux_ascend_1_910b_64gx8(return_device=4, callback=adjust_memory),
        linux_ascend_2_910b_64gx8(return_device=4, callback=adjust_memory),
        linux_ascend_3_910b_64gx8(return_device=2),
        linux_ascend_4_910b_64gx8(return_device=2),
    ]
    model_instances = [
        ModelInstance(
            id=worker.id * 10 + gpu.index,
            worker_id=worker.id,
            gpu_indexes=[gpu.index],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu.index: gpu.memory.allocated}
            ),
        )
        for worker in workers
        for gpu in worker.status.gpu_devices
        if gpu.memory.allocated
    ]

    if index == 2:
        for device in workers[0].status.gpu_devices:
            device.type = "unknown"

    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, m, model_instances, resource_view=ResourceView(model_instances)
    )

    with (
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=model_instances,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        await resource_fit_selector.select_candidates(workers)
        assert resource_fit_selector.get_messages() == expect_msg


@pytest.mark.parametrize(
    "index, m, expect_msg",
    [
        (
            1,
            new_model(
                id=1,
                name="automatic_multi_workers_selection_3",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen2.5-72B-Instruct",
                cpu_offloading=False,
                backend_parameters=[
                    "--max-seq-len=32768",
                    "--npu-memory-fraction=0.9",
                    "--trust-remote-code",
                ],
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:0",
                        "ascend_0:cann:2",
                        "ascend_1:cann:0",
                        "ascend_1:cann:2",
                        "ascend_2:cann:0",
                        "ascend_2:cann:2",
                        "ascend_3:cann:0",
                        "ascend_3:cann:2",
                    ],
                    gpus_per_replica=8,
                ),
            ),
            [
                """- The model requires approximately 156.24 GiB VRAM and 0.5 GiB RAM.
- With --npu-memory-fraction=0.9, all GPUs combined need to provide at least 173.60 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Selected GPUs have 307.20 GiB allocatable VRAM, 0/8 of GPUs meet the VRAM utilization ratio, providing 0.00 GiB of allocatable VRAM."""
            ],
        ),
        (
            2,
            new_model(
                id=1,
                name="automatic_multi_workers_selection_3",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen2.5-72B-Instruct",
                cpu_offloading=False,
                backend_parameters=[
                    "--max-seq-len=32768",
                    "--npu-memory-fraction=0.1",
                    "--trust-remote-code",
                ],
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:0",
                        "ascend_0:cann:2",
                        "ascend_1:cann:0",
                        "ascend_1:cann:2",
                        "ascend_2:cann:0",
                        "ascend_2:cann:2",
                        "ascend_3:cann:0",
                        "ascend_3:cann:2",
                    ],
                    gpus_per_replica=8,
                ),
            ),
            [
                """- The model requires approximately 156.24 GiB VRAM and 0.5 GiB RAM.
- With --npu-memory-fraction=0.1, all GPUs combined need to provide at least 1562.40 GiB of total VRAM and each GPU needs at least 10% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Selected GPUs have 307.20 GiB allocatable VRAM, 8/8 of GPUs meet the VRAM utilization ratio, providing 51.20 GiB of allocatable VRAM."""
            ],
        ),
        (
            3,
            new_model(
                id=1,
                name="automatic_multi_workers_selection_3",
                replicas=1,
                huggingface_repo_id="Qwen/Qwen2.5-72B-Instruct",
                cpu_offloading=False,
                backend_parameters=[
                    "--max-seq-len=32768",
                    "--npu-memory-fraction=0.9",
                    "--trust-remote-code",
                ],
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:cann:0",
                        "ascend_0:cann:2",
                        "ascend_1:cann:0",
                        "ascend_1:cann:2",
                        "ascend_2:cann:0",
                        "ascend_2:cann:2",
                        "ascend_3:cann:0",
                        "ascend_3:cann:2",
                    ],
                    gpus_per_replica=8,
                ),
            ),
            [
                """- The model requires approximately 156.24 GiB VRAM and 0.5 GiB RAM.
- With --npu-memory-fraction=0.9, all GPUs combined need to provide at least 173.60 GiB of total VRAM and each GPU needs at least 90% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Selected GPUs have 307.20 GiB allocatable VRAM, 0/8 of GPUs meet the VRAM utilization ratio, providing 0.00 GiB of allocatable VRAM.
- Worker ascend_0 requires 0.5 GiB of RAM, but only 0.0 GiB is allocatable.
- Worker ascend_1 requires 0.5 GiB of RAM, but only 0.0 GiB is allocatable.
- Worker ascend_2 requires 0.5 GiB of RAM, but only 0.0 GiB is allocatable.
- Worker ascend_3 requires 0.5 GiB of RAM, but only 0.0 GiB is allocatable."""
            ],
        ),
        (
            1,
            new_model(
                id=1,
                name="vocab_size_tp_divisibility_check",
                replicas=1,
                huggingface_repo_id="openai-community/gpt2",
                cpu_offloading=False,
                backend_parameters=[
                    "--tensor-parallel-size=4",
                    "--trust-remote-code",
                ],
                gpu_selector=GPUSelector(
                    gpu_ids=[
                        "ascend_0:npu:0",
                        "ascend_0:npu:1",
                        "ascend_1:npu:0",
                        "ascend_1:npu:1",
                    ],
                    gpus_per_replica=4,
                ),
                backend=BackendEnum.ASCEND_MINDIE.value,
            ),
            [
                "Model's vocabulary size (50257) must be divisible by the --tensor-parallel-size (4).",
                "",
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_4x_64gx4_manually_check_msg(  # noqa: C901
    config, index, m, expect_msg
):
    def adjust_memory(worker):
        # Adjust the memory utilization of the 1st and 2nd workers.
        # The 0th and 2nd devices of 1st worker have allocated 60%,
        # while the 0th and 2nd devices of 2nd worker have allocated 40%.
        if worker.id == 1:
            for dev in worker.status.gpu_devices:
                if dev.index in [0, 1, 2, 3]:
                    dev.memory.utilization_rate = 40.0
                    dev.memory.used = 309847529063
                    dev.memory.allocated = 27487790695
        elif worker.id == 2:
            for dev in worker.status.gpu_devices:
                if dev.index in [0, 1, 2, 3]:
                    dev.memory.utilization_rate = 40.0
                    dev.memory.used = 309847529063
                    dev.memory.allocated = 27487790695
        elif worker.id == 3:
            for dev in worker.status.gpu_devices:
                if dev.index in [0, 1, 2, 3]:
                    dev.memory.utilization_rate = 40.0
                    dev.memory.used = 309847529063
                    dev.memory.allocated = 27487790695
        elif worker.id == 4:
            for dev in worker.status.gpu_devices:
                if dev.index in [0, 1, 2, 3]:
                    dev.memory.utilization_rate = 40.0
                    dev.memory.used = 309847529063
                    dev.memory.allocated = 27487790695

    workers = [
        linux_ascend_1_910b_64gx8(return_device=4, callback=adjust_memory),
        linux_ascend_2_910b_64gx8(return_device=4, callback=adjust_memory),
        linux_ascend_3_910b_64gx8(return_device=4, callback=adjust_memory),
        linux_ascend_4_910b_64gx8(return_device=4, callback=adjust_memory),
    ]
    model_instances = [
        ModelInstance(
            id=worker.id * 10 + gpu.index,
            worker_id=worker.id,
            gpu_indexes=[gpu.index],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu.index: gpu.memory.allocated}
            ),
        )
        for worker in workers
        for gpu in worker.status.gpu_devices
        if gpu.memory.allocated
    ]

    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, m, model_instances, resource_view=ResourceView(model_instances)
    )
    if index == 3:
        for worker in workers:
            worker.system_reserved.ram = worker.status.memory.total - 500

    # Fixed hub metadata keeps scheduling diagnostics independent of remote updates.
    is_gpt2 = m.huggingface_repo_id == "openai-community/gpt2"
    pretrained = PretrainedConfig(
        architectures=["GPT2LMHeadModel" if is_gpt2 else "Qwen2ForCausalLM"],
        vocab_size=50257 if is_gpt2 else 152064,
        hidden_size=768 if is_gpt2 else 8192,
        num_hidden_layers=12 if is_gpt2 else 80,
        num_attention_heads=12 if is_gpt2 else 64,
        num_key_value_heads=12 if is_gpt2 else 8,
        max_position_embeddings=1024 if is_gpt2 else 32768,
        dtype="bfloat16",
    )
    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=pretrained),
        ),
        patch(
            "gpustack.policies.candidate_selectors.ascend_mindie_resource_fit_selector.get_model_weight_size",
            return_value=int(135.4275 * 1024**3),
        ),
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=model_instances,
        ),
        patch(
            'gpustack.policies.candidate_selectors.base_candidate_selector.get_worker_model_instances',
            return_value=model_instances,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        candidates = await resource_fit_selector.select_candidates(workers)
        assert resource_fit_selector.get_messages() == expect_msg
        if index == 3:
            # Single-replica manual placement permits RAM overcommit on every node.
            assert len(candidates) == 1
            assert candidates[0].overcommit
            claims = [candidates[0].computed_resource_claim] + [
                sw.computed_resource_claim for sw in candidates[0].subordinate_workers
            ]
            assert len(claims) == 4
            assert all(claim.ram == 512 * 1024**2 for claim in claims)


@pytest.mark.parametrize(
    "case_name, m, workers, expected_candidates",
    [
        # Auto schedule for DeepSeekV32 model
        (
            "auto_select_deepseekv32_model",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="deepseek-ai/DeepSeek-V3.2",
                backend_version="0.11.0",
            ),
            [linux_ascend_1_910b_64gx8(), linux_ascend_2_910b_64gx8()],
            [
                expected_candidate(
                    1,
                    "ascend_0",
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    {
                        0: 54975581388,
                        1: 54975581388,
                        2: 54975581388,
                        3: 54975581388,
                        4: 54975581388,
                        5: 54975581388,
                        6: 54975581388,
                        7: 54975581388,
                    },
                    ram=536870912,
                    subworkers=[
                        ModelInstanceSubordinateWorker(
                            worker_id=2,
                            worker_ip="192.168.50.2",
                            total_gpus=8,
                            gpu_indexes=[0, 1, 2, 3, 4, 5, 6, 7],
                            gpu_addresses=[
                                '29.17.48.42',
                                '29.17.57.33',
                                '29.17.51.79',
                                '29.17.48.42',
                                '29.17.45.217',
                                '29.17.67.78',
                                '29.17.114.33',
                                '29.17.105.72',
                            ],
                            computed_resource_claim=ComputedResourceClaim(
                                is_unified_memory=False,
                                vram={
                                    0: 54975581388,
                                    1: 54975581388,
                                    2: 54975581388,
                                    3: 54975581388,
                                    4: 54975581388,
                                    5: 54975581388,
                                    6: 54975581388,
                                    7: 54975581388,
                                },
                                ram=536870912,
                            ),
                        )
                    ],
                )
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates(config, case_name, m, workers, expected_candidates):
    model_instances = [
        ModelInstance(
            id=worker.id * 10 + gpu.index,
            worker_id=worker.id,
            gpu_indexes=[gpu.index],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu.index: gpu.memory.allocated}
            ),
        )
        for worker in workers
        for gpu in worker.status.gpu_devices
        if gpu.memory.allocated
    ]

    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, m, model_instances, resource_view=ResourceView(model_instances)
    )

    with (
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=model_instances,
        ),
        patch(
            'gpustack.policies.candidate_selectors.base_candidate_selector.get_worker_model_instances',
            return_value=model_instances,
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        actual = await resource_fit_selector.select_candidates(workers)
        compare_candidates(actual, expected_candidates)


# ---------------------------------------------------------------------------
# LoRA VRAM – schedule through AscendMindIEResourceFitSelector (ModelScope source)
#
# AscendMindIE allocates per-NPU VRAM = int(total × npu_memory_fraction).
# Default npu_memory_fraction = 0.8, Ascend 910B 64 GiB NPU:
#   int(68_719_476_736 × 0.8) = 54_975_581_388
#
# LoRA adapter weights are added to the base model weight term in _estimate_usage.
# When adapter weights cannot be resolved, the extra term is zero and scheduling
# matches the no-LoRA baseline (see test_lora_vram_estimation).
# ---------------------------------------------------------------------------

_MINDIE_NPU_PER_DEVICE_VRAM = int(68_719_476_736 * 0.8)  # 54_975_581_388

_MOCK_PRETRAINED_MINDIE_LORA_EST = SimpleNamespace(
    architectures=["Qwen2ForCausalLM"],
    num_attention_heads=64,
    num_key_value_heads=8,
    hidden_size=4096,
    vocab_size=152064,
    num_hidden_layers=32,
    head_dim=128,
    torch_dtype="bfloat16",
    max_position_embeddings=8192,
)

# Mirrors the HuggingFace config of deepseek-ai/DeepSeek-R1-0528 so the
# pretrained-config path doesn't hit ModelScope in CI (the real download can
# exceed the 15s timeout in get_pretrained_config_with_workers and flake).
_MOCK_PRETRAINED_DEEPSEEK_R1_0528 = SimpleNamespace(
    architectures=["DeepseekV3ForCausalLM"],
    num_hidden_layers=61,
    hidden_size=7168,
    vocab_size=129280,
    num_attention_heads=128,
    num_key_value_heads=128,
    n_group=8,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    qk_nope_head_dim=128,
    v_head_dim=128,
    torch_dtype="bfloat16",
    quantization_config={
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
    },
    moe_intermediate_size=2048,
    n_routed_experts=256,
    n_shared_experts=1,
    max_position_embeddings=163840,
    rope_scaling={
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 40,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
        "type": "yarn",
    },
)

# Same offline-mocking rationale as _MOCK_PRETRAINED_DEEPSEEK_R1_0528 above:
# the 3x test's Qwen/Qwen3-4B config was still fetched from ModelScope on
# every run, which the same 15s timeout turns into a CI flake.
_MOCK_PRETRAINED_QWEN3_4B = SimpleNamespace(
    architectures=["Qwen3ForCausalLM"],
    num_hidden_layers=36,
    hidden_size=2560,
    vocab_size=151936,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    torch_dtype="bfloat16",
    max_position_embeddings=131072,
)


@pytest.mark.parametrize(
    "case_name, lora_list",
    [
        # LoRA adapters configured: same placement when extra LoRA weight still fits.
        (
            "with_lora",
            [
                LoraListEntry(
                    lora_name="adapter1",
                    lora_repo_name="user/adapter1",
                    source=SourceEnum.MODEL_SCOPE.value,
                )
            ],
        ),
        # No LoRA: baseline scheduling output.
        (
            "no_lora",
            None,
        ),
    ],
)
@pytest.mark.asyncio
async def test_lora_vram_estimation(config, case_name, lora_list):
    model = new_model(
        id=1,
        name="test-mindie-lora",
        model_scope_model_id="Qwen/Qwen3-4B",
        lora_list=lora_list,
    )
    workers = [linux_ascend_1_910b_64gx8(return_device=1)]
    resource_fit_selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )

    def fake_weight_size(m, token=None):
        return 2 * 1024**3

    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=_MOCK_PRETRAINED_MINDIE_LORA_EST),
        ),
        patch(
            "gpustack.policies.candidate_selectors.ascend_mindie_resource_fit_selector.get_model_weight_size",
            side_effect=fake_weight_size,
        ),
        patch(
            "gpustack.policies.utils.get_model_weight_size",
            side_effect=fake_weight_size,
        ),
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=[],
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        actual_candidates = await resource_fit_selector.select_candidates(workers)
    expected = [
        expected_candidate(1, "ascend_0", [0], {0: _MINDIE_NPU_PER_DEVICE_VRAM}),
    ]
    try:
        compare_candidates(actual_candidates, expected)
    except AssertionError as e:
        raise AssertionError(f"Test case '{case_name}' failed: {str(e)}") from e


@pytest.mark.asyncio
async def test_lora_vram_claim_in_diagnostic_message(config):
    """
    LoRA weights are included in MindIE VRAM estimation (added to base weight).
    The diagnostic message line reports the combined VRAM when resources are insufficient.
    """
    base_bytes = 50 * 1024**3
    lora_bytes = 4 * 1024**3
    lora_repo = "user/lora-adapter-vram-test"

    mock_pretrained = SimpleNamespace(
        architectures=["Qwen2ForCausalLM"],
        num_attention_heads=64,
        num_key_value_heads=8,
        hidden_size=4096,
        vocab_size=152064,
        num_hidden_layers=4,
        head_dim=128,
        torch_dtype="bfloat16",
        max_position_embeddings=2048,
    )

    def fake_get_model_weight_size(model, token=None):
        if getattr(model, "huggingface_repo_id", None) == lora_repo:
            return lora_bytes
        return base_bytes

    model_with_lora = new_model(
        id=1,
        name="test-mindie-lora-vram-msg",
        replicas=1,
        huggingface_repo_id="Qwen/Qwen3-4B",
        cpu_offloading=False,
        backend=BackendEnum.ASCEND_MINDIE.value,
        backend_parameters=[
            "--max-seq-len=512",
            "--max-batch-size=1",
            "--npu-memory-fraction=0.8",
            "--trust-remote-code",
        ],
        distributed_inference_across_workers=False,
        lora_list=[
            LoraListEntry(
                lora_name="adapter1",
                lora_repo_name=lora_repo,
                source=SourceEnum.HUGGING_FACE.value,
            )
        ],
    )
    model_no_lora = new_model(
        id=1,
        name="test-mindie-lora-vram-msg",
        replicas=1,
        huggingface_repo_id="Qwen/Qwen3-4B",
        cpu_offloading=False,
        backend=BackendEnum.ASCEND_MINDIE.value,
        backend_parameters=model_with_lora.backend_parameters,
        distributed_inference_across_workers=False,
        lora_list=None,
    )
    workers = [linux_ascend_1_910b_64gx8(return_device=1)]

    expect_msg = [
        "- The model requires approximately 57.01 GiB VRAM and 0.5 GiB RAM.\n"
        "- With --npu-memory-fraction=0.8, all GPUs combined need to provide at least 71.26 GiB of total VRAM and each GPU needs at least 80% of its total VRAM allocatable.\n"
        "- The largest available worker has 51.2 GiB allocatable VRAM, 1/1 of GPUs meet the VRAM utilization ratio, providing 40.96 GiB of allocatable VRAM."
    ]

    with (
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_pretrained_config_with_workers",
            new=AsyncMock(return_value=mock_pretrained),
        ),
        patch(
            "gpustack.policies.candidate_selectors.ascend_mindie_resource_fit_selector.get_model_weight_size",
            side_effect=fake_get_model_weight_size,
        ),
        patch(
            "gpustack.policies.utils.get_model_weight_size",
            side_effect=fake_get_model_weight_size,
        ),
        patch(
            "gpustack.policies.utils.get_worker_model_instances",
            return_value=[],
        ),
        patch(
            "gpustack.policies.candidate_selectors.base_candidate_selector.get_worker_model_instances",
            return_value=[],
        ),
        patch(
            "gpustack.schemas.workers.Worker.all",
            return_value=workers,
        ),
    ):
        s_a = AscendMindIEResourceFitSelector(
            config, model_with_lora, [], resource_view=ResourceView([])
        )
        await s_a._init_model_parameters(workers)
        u_with = await s_a._estimate_usage(workers)
        s_b = AscendMindIEResourceFitSelector(
            config, model_no_lora, [], resource_view=ResourceView([])
        )
        await s_b._init_model_parameters(workers)
        u_no = await s_b._estimate_usage(workers)
        assert u_with.vram - u_no.vram == lora_bytes

        selector = AscendMindIEResourceFitSelector(
            config, model_with_lora, [], resource_view=ResourceView([])
        )
        await selector._init_model_parameters(workers)
        await selector.select_candidates(workers)

    assert selector._diagnostic_messages == expect_msg


@pytest.mark.asyncio
async def test_automatic_single_worker_uses_power_of_two_tp(config):
    """Automatic single-worker selection skips non-power-of-two TP widths."""
    worker = linux_ascend_1_910b_64gx8()
    model = new_model(
        1,
        "mindie-auto-single-pow2",
        huggingface_repo_id="test/mindie-48h",
        backend=BackendEnum.ASCEND_MINDIE,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(130 << 30)},
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(num_attention_heads=48, vocab_size=92544)
    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=pretrained),
    ):
        candidates = await selector.select_candidates([worker])

    assert len(candidates) == 1
    assert len(candidates[0].gpu_indexes) == 4
    assert candidates[0].parallelism == {"tp": 4, "pp": 1, "dp": 1}
    params = AscendMindIEParameters(local_world_size=4, world_size=4)
    params.from_args_and_envs(["--trust-remote-code"], {})
    assert params.tensor_parallel_size == 4


@pytest.mark.asyncio
async def test_automatic_single_worker_skips_worker_with_only_non_power_of_two_fit(
    config,
):
    """Skip a single worker whose only VRAM-fitting width is not a power of two."""
    workers = [
        linux_ascend_1_910b_64gx8(return_device=3),
        linux_ascend_2_910b_64gx8(return_device=3),
    ]
    model = new_model(
        1,
        "mindie-auto-skip-3gpu-single",
        huggingface_repo_id="test/mindie-48h",
        backend=BackendEnum.ASCEND_MINDIE,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(130 << 30)},
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(num_attention_heads=48, vocab_size=92544)
    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=pretrained),
    ):
        candidates = await selector.select_candidates(workers)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert len(candidate.gpu_indexes) == 2
    assert len(candidate.subordinate_workers) == 1
    assert len(candidate.subordinate_workers[0].gpu_indexes) == 2
    assert candidate.parallelism == {"tp": 4, "pp": 1, "dp": 1}


@pytest.mark.parametrize(
    "num_attention_heads, vocab_size",
    [
        (128, 129280),
        (48, 92544),
    ],
    ids=["128_heads", "48_heads"],
)
@pytest.mark.asyncio
async def test_automatic_multi_worker_stops_at_minimal_valid_tp_on_three_workers(
    config, num_attention_heads, vocab_size
):
    """Automatic distributed placement stops once two workers satisfy VRAM and TP rules."""
    workers = [
        linux_ascend_1_910b_64gx8(),
        linux_ascend_2_910b_64gx8(),
        linux_ascend_3_910b_64gx8(),
    ]
    model = new_model(
        1,
        "mindie-auto-multi-3w",
        huggingface_repo_id="test/mindie-large",
        backend=BackendEnum.ASCEND_MINDIE,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(500 << 30)},
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(
        num_attention_heads=num_attention_heads, vocab_size=vocab_size
    )
    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=pretrained),
    ):
        candidates = await selector.select_candidates(workers)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert len(candidate.gpu_indexes) == 8
    assert len(candidate.subordinate_workers) == 1
    assert len(candidate.subordinate_workers[0].gpu_indexes) == 8
    assert candidate.parallelism == {"tp": 16, "pp": 1, "dp": 1}
    params = AscendMindIEParameters(local_world_size=8, world_size=16)
    params.from_args_and_envs(["--trust-remote-code"], {})
    assert params.tensor_parallel_size == 16


@pytest.mark.asyncio
async def test_automatic_multi_worker_does_not_overallocate_extra_workers(config):
    """Stop adding workers once automatic placement meets a valid TP width."""
    workers = [
        linux_ascend_1_910b_64gx8(),
        linux_ascend_2_910b_64gx8(),
        linux_ascend_3_910b_64gx8(),
        linux_ascend_4_910b_64gx8(),
    ]
    model = new_model(
        1,
        "mindie-auto-multi-4w",
        huggingface_repo_id="test/mindie-large",
        backend=BackendEnum.ASCEND_MINDIE,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(500 << 30)},
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(num_attention_heads=128, vocab_size=129280)
    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=pretrained),
    ):
        candidates = await selector.select_candidates(workers)

    per_worker_widths = {
        len(c.gpu_indexes): 1 + len(c.subordinate_workers or []) for c in candidates
    }
    assert per_worker_widths[8] == 2
    assert all(
        c.parallelism["tp"] == 16
        and c.parallelism["tp"] & (c.parallelism["tp"] - 1) == 0
        for c in candidates
    )


@pytest.mark.asyncio
async def test_automatic_multi_worker_reaches_four_workers_before_stopping_on_five(
    config,
):
    """Continue past non-power-of-two worker counts and stop at the next valid TP."""
    extra_worker = linux_ascend_4_910b_64gx8(return_device=4)
    extra_worker.id = 5
    extra_worker.name = "ascend_4"
    extra_worker.ip = "192.168.50.8"
    workers = [
        linux_ascend_1_910b_64gx8(return_device=4),
        linux_ascend_2_910b_64gx8(return_device=4),
        linux_ascend_3_910b_64gx8(return_device=4),
        linux_ascend_4_910b_64gx8(return_device=4),
        extra_worker,
    ]
    model = new_model(
        1,
        "mindie-auto-multi-5w",
        huggingface_repo_id="test/mindie-64h",
        backend=BackendEnum.ASCEND_MINDIE,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(500 << 30)},
    )
    selector = AscendMindIEResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    pretrained = PretrainedConfig(num_attention_heads=64, vocab_size=152064)
    with patch.object(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        new=AsyncMock(return_value=pretrained),
    ):
        candidates = await selector.select_candidates(workers)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert len(candidate.gpu_indexes) == 4
    assert len(candidate.subordinate_workers) == 3
    assert candidate.parallelism == {"tp": 16, "pp": 1, "dp": 1}
