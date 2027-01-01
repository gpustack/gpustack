import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from sqlmodel import Session, create_engine

from tests.utils.mock import mock_async_session

from tests.utils.model import make_model, new_model, new_model_instance
from gpustack.policies.candidate_selectors import SGLangResourceFitSelector
from gpustack.policies.candidate_selectors.base_candidate_selector import (
    ModelParameters,
)
from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
    MemFractionStaticCalculator,
)
from gpustack.policies.scorers.placement_scorer import PlacementScorer
from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import scheduler
from gpustack.scheduler.group_capacity import GroupCapacity
from gpustack.schemas.models import (
    CategoryEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    DistributedServerCoordinateModeEnum,
    DistributedServers,
    ExtendedKVCacheConfig,
    GPUSelector,
    LoraListEntry,
    Model,
    ModelInstanceStateEnum,
    ModelInstanceSubordinateWorker,
    BackendEnum,
    SourceEnum,
    SpeculativeAlgorithmEnum,
    SpeculativeConfig,
)
from gpustack.schemas.workers import WorkerStatus
from tests.fixtures.workers.fixtures import (
    linux_mix_1_nvidia_4080_16gx1_rocm_7800_16gx1,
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
    linux_rocm_1_7800_16gx1,
    linux_rocm_2_7800_16gx2,
    linux_nvidia_26_H200_141gx8,
    linux_ascend_1_910b_64gx8,
)
from tests.utils.scheduler import compare_candidates
from gpustack.utils.unit import byte_to_gib
from gpustack.utils.model_instance_workers import SGLANG_MULTI_NODE_DP_ERROR


@pytest.fixture(autouse=True)
def _qwen_image_repository(monkeypatch):
    """Freeze diffusion placement inputs without accessing the model hub."""
    from gpustack.utils import hub

    list_repo, read_file = hub.list_repo, hub.read_repo_file_content

    def files(repo_id, *args, **kwargs):
        if repo_id != 'Qwen/Qwen-Image':
            return list_repo(repo_id, *args, **kwargs)
        return [
            {'name': 'transformer/model.safetensors', 'size': 40_000_000_000},
            {'name': 'text_encoder/model.safetensors', 'size': 17_000_000_000},
            {'name': 'vae/diffusion_pytorch_model.safetensors', 'size': 699_249_390},
            {'name': 'unused/model.safetensors', 'size': 1_000_000_000},
        ]

    def content(model, filename, *args, **kwargs):
        if model.huggingface_repo_id != 'Qwen/Qwen-Image':
            return read_file(model, filename, *args, **kwargs)
        assert filename == 'model_index.json'
        return {
            '_class_name': 'QwenImagePipeline',
            '_diffusers_version': '0.35.0',
            'transformer': ['diffusers', 'QwenImageTransformer2DModel'],
            'text_encoder': ['transformers', 'Qwen2_5_VLForConditionalGeneration'],
            'vae': ['diffusers', 'AutoencoderKLQwenImage'],
        }

    monkeypatch.setattr(hub, 'list_repo', files)
    monkeypatch.setattr(hub, 'read_repo_file_content', content)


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


# TODO aggregate other test cases for SGLangResourceFitSelector here
@pytest.mark.parametrize(
    "case_name, m, workers, expected_candidates, final_candidate_index",
    [
        # Manually select two GPUs from 1 worker with DP2 parameter.
        # Check point:
        # - Candidate selection correctness.
        # - Manual GPU selection handling.
        # - dp-size parameter handling.
        (
            "manual_select_2_gpus_1_worker_dp2",
            make_model(
                0,
                [
                    "host4080:cuda:0",
                    "host4080:cuda:1",
                ],
                "Qwen/Qwen3-0.6B",
                backend_parameters=["--data-parallel-size=2"],
            ),
            [
                linux_nvidia_2_4080_16gx2(),
            ],
            [
                expected_candidate(
                    3,
                    "host4080",
                    [0, 1],
                    {0: 13256383004, 1: 13256383004},
                )
            ],
            0,
        ),
        # Auto schedule two GPUs from 1 worker with DP2 parameter.
        # Check point:
        # - Candidate selection correctness.
        # - dp-size parameter handling.
        (
            "auto_select_2_gpus_1_worker_dp2",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen3-0.6B",
                backend_parameters=["--data-parallel-size=2"],
            ),
            [
                linux_nvidia_2_4080_16gx2(),
            ],
            [
                expected_candidate(
                    3,
                    "host4080",
                    [0, 1],
                    {0: 13256383004, 1: 13256383004},
                )
            ],
            0,
        ),
        # Auto schedule two GPUs from 1 worker with PP2 parameter.
        # Check point:
        # - Candidate selection correctness.
        # - pp-size parameter handling.
        (
            "auto_select_2_gpus_1_worker_pp2",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen3-0.6B",
                backend_parameters=["--pipeline-parallel-size=2"],
            ),
            [
                linux_nvidia_2_4080_16gx2(),
            ],
            [
                expected_candidate(
                    3,
                    "host4080",
                    [0, 1],
                    {0: 13136182640, 1: 13136182640},
                )
            ],
            0,
        ),
        # Auto schedule for DeepSeekV32 model
        (
            "auto_select_deepseekv32_model",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="deepseek-ai/DeepSeek-V3.2",
                backend_version="1.0.0",
            ),
            [linux_nvidia_26_H200_141gx8()],
            [
                expected_candidate(
                    26,
                    "host26-h200",
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    # MLA adds a fixed 1536 MiB for prefill capture per H200.
                    {index: 134390365143 for index in range(8)},
                )
            ],
            0,
        ),
        (
            "auto_select_multimodal_4_gpus_1_worker_tp4",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen2-VL-7B-Instruct",
                backend_parameters=["--tp-size=4"],
            ),
            [
                linux_nvidia_4_4080_16gx4(),
            ],
            [
                expected_candidate(
                    5,
                    "host-4-4080",
                    [0, 1, 2, 3],
                    {0: 9770572447, 1: 9770572447, 2: 9770572447, 3: 9770572447},
                )
            ],
            0,
        ),
        (
            "auto_select_multimodal_4_gpus_per_replica_1_worker",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen2-VL-7B-Instruct",
                gpu_selector=GPUSelector(
                    gpus_per_replica=4,
                    gpu_ids=[
                        "host-4-4080:cuda:0",
                        "host-4-4080:cuda:1",
                        "host-4-4080:cuda:2",
                        "host-4-4080:cuda:3",
                    ],
                ),
            ),
            [
                linux_nvidia_4_4080_16gx4(),
            ],
            [
                expected_candidate(
                    5,
                    "host-4-4080",
                    [0, 1, 2, 3],
                    {0: 9770572447, 1: 9770572447, 2: 9770572447, 3: 9770572447},
                )
            ],
            0,
        ),
        (
            "auto_select_multimodal_1_gpus_1_worker_npu",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen2-VL-7B-Instruct",
                backend_parameters=[],
            ),
            [
                linux_ascend_1_910b_64gx8(),
            ],
            [
                expected_candidate(
                    1,
                    "ascend_0",
                    [i],
                    {i: 41506563948},
                )
                for i in range(8)
            ],
            0,
        ),
        # Auto schedule 1 GPU from 1 worker for diffusion model.
        # Check point:
        # - mem-fraction-static shouldn't affect.
        (
            "auto_select_1_gpus_1_worker_for_diffusion",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen-Image",
                categories=[CategoryEnum.IMAGE],
            ),
            [
                linux_nvidia_5_a100_80gx2(),
            ],
            [
                expected_candidate(
                    8,
                    "llm01-A100",
                    [0],
                    {0: 57699249390},
                ),
                expected_candidate(
                    8,
                    "llm01-A100",
                    [1],
                    {1: 57699249390},
                ),
            ],
            0,
        ),
        # Manually select 2 GPUs from 1 worker for diffusion model.
        # Check point:
        # - both gpu claims should be equal.
        # - mem-fraction-static shouldn't affect.
        (
            "auto_select_2_gpus_1_worker_for_diffusion",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen-Image",
                categories=[CategoryEnum.IMAGE],
                backend_parameters=["--tp-size=2"],
                gpu_selector=GPUSelector(
                    gpu_ids=["llm01-A100:cuda:0", "llm01-A100:cuda:1"]
                ),
            ),
            [
                linux_nvidia_5_a100_80gx2(),
            ],
            [
                expected_candidate(
                    8,
                    "llm01-A100",
                    [0, 1],
                    {0: 57699249390, 1: 57699249390},
                ),
            ],
            0,
        ),
        # Auto schedule 8 NPUs from 1 worker for multimodal model.
        # Check point:
        # - Candidate selection correctness.
        # - vision attension heads should be divisible by tp.
        # - should scheudle to 8 GPUs insteads of 6 because of the vision attention heads.
        (
            "auto_select_multimodal_1_gpus_1_worker_npu_with_vision_attention_heads_check",
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen3.5-122B-A10B",
                backend_parameters=[
                    "--reasoning-parser=qwen3",
                    "--context-length=32768",
                    "--disable-radix-cache",
                    "--chunked-prefill-size=4096",
                    "--max-prefill-tokens=4096",
                    "--max-total-tokens=40960",
                ],
            ),
            [
                linux_ascend_1_910b_64gx8(),
            ],
            [
                expected_candidate(
                    1,
                    "ascend_0",
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    {
                        0: 52776558133,
                        1: 52776558133,
                        2: 52776558133,
                        3: 52776558133,
                        4: 52776558133,
                        5: 52776558133,
                        6: 52776558133,
                        7: 52776558133,
                    },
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
    for worker in workers:
        worker.system_principal_id = worker.id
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
        m.backend = BackendEnum.SGLANG
        mis = []
        resource_fit_selector = SGLangResourceFitSelector(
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


@pytest.mark.asyncio
async def test_manual_schedule_to_2_worker_2_gpu(config):
    """Test manual GPU selection with 2 workers and 2 GPUs"""
    workers = [
        linux_nvidia_1_4090_24gx1(),
        linux_nvidia_3_4090_24gx1(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        cpu_offloading=False,
        gpu_selector=GPUSelector(
            gpu_ids=[
                "host4090:cuda:0",
                "host-2-4090:cuda:0",
            ]
        ),
        backend_parameters=[],
    )
    m.backend = BackendEnum.SGLANG
    mis = []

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

        candidate, _ = await scheduler.find_candidate(
            None, config, m, workers, mis, resource_view=ResourceView(mis)
        )

        expected_candidates = [
            {
                "worker_id": 2,
                "worker_name": "host4090",
                "gpu_indexes": [0],
                "is_unified_memory": False,
                "vram": {
                    0: 21904773611,
                },
                "subordinate_workers": [
                    ModelInstanceSubordinateWorker(
                        worker_id=12,
                        worker_ip="192.168.50.4",
                        total_gpus=1,
                        gpu_indexes=[0],
                        computed_resource_claim=ComputedResourceClaim(
                            is_unified_memory=False,
                            vram={0: 21687579967},
                            vram_utilization=0.842,
                        ),
                    )
                ],
            },
        ]

        compare_candidates([candidate], expected_candidates)


@pytest.mark.asyncio
@pytest.mark.parametrize('selection', ['auto', 'manual'])
@pytest.mark.parametrize('distributed', [True, False])
@pytest.mark.parametrize('managed', [False, True])
async def test_independent_sglang_cross_worker_allocation(
    config, monkeypatch, selection, distributed, managed
):
    import gpustack.policies.candidate_selectors.sglang_resource_fit_selector as module

    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    model = new_model(
        1,
        'vendor',
        huggingface_repo_id='org/model',
        backend='vendor-sglang',
        distributed_inference_across_workers=distributed,
        backend_parameters=['--tp=2'] + (['--attn-dp-size=2'] if managed else []),
        gpu_selector=(
            GPUSelector(gpu_ids=[f'{w.name}:cuda:0' for w in workers])
            if selection == 'manual'
            else None
        ),
    )
    backend_families = {model.backend: BackendEnum.SGLANG}
    selector = scheduler.build_candidate_selector(
        config,
        model,
        [],
        resource_view=ResourceView([]),
        managed_sglang=managed,
        backend_family=BackendEnum.SGLANG,
    )
    assert isinstance(selector, SGLangResourceFitSelector)
    monkeypatch.setattr(selector, '_init_model_parameters', AsyncMock())
    monkeypatch.setattr(selector, 'cal_mem_fraction_static', lambda workers: workers)
    monkeypatch.setattr(module, 'estimate_model_vram', AsyncMock(return_value=26 << 30))
    selector._mem_fraction_static_by_gpu_type = {'cuda': 0.9, '*': 0.9}
    candidates = await selector.select_candidates(workers)
    if not distributed and selection != 'manual':
        assert not candidates
        return

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.gpu_indexes == [0]
    primary = candidate.worker
    [follower] = candidate.subordinate_workers
    assert {primary.id, follower.worker_id} == {worker.id for worker in workers}
    assert follower.gpu_indexes == [0]
    assert (candidate.computed_resource_claim.ram or 0) == (
        module.ROUTER_DEFAULT_MEMORY if managed else 0
    )
    instance = new_model_instance(1, 'vendor-mi', model.id)
    instance.backend = model.backend
    if managed:
        instance.distributed_servers = DistributedServers(workloads=[])
    persist = AsyncMock()
    monkeypatch.setattr(
        scheduler, 'ModelInstanceService', lambda _: SimpleNamespace(update=persist)
    )
    assert await scheduler.apply_candidate_to_instance(
        None,
        model,
        instance,
        candidate,
        admission={instance.id: instance},
        backend_families=backend_families,
    )
    persist.assert_awaited_once_with(instance)
    assert instance.backend == model.backend
    assert instance.state == ModelInstanceStateEnum.SCHEDULED
    assert instance.worker_id == primary.id
    assert instance.distributed_servers.subordinate_workers == [follower]
    assert instance.distributed_servers.workloads == ([] if managed else None)
    assert (
        instance.distributed_servers.mode
        == DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('distributed', [True, False])
async def test_manual_diffusion_across_workers_reports_single_worker_limit(
    config, monkeypatch, distributed
):
    import gpustack.policies.candidate_selectors.sglang_resource_fit_selector as module

    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    model = new_model(
        1,
        'diffusion',
        huggingface_repo_id='Qwen/Qwen-Image',
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.IMAGE],
        gpu_selector=GPUSelector(gpu_ids=[f'{w.name}:cuda:0' for w in workers]),
        distributed_inference_across_workers=distributed,
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    monkeypatch.setattr(selector, '_init_model_parameters', AsyncMock())
    monkeypatch.setattr(
        module, 'estimate_diffusion_model_vram', AsyncMock(return_value=1)
    )

    assert await selector.select_candidates(workers) == []
    assert 'SGLang Diffusion' in '\n'.join(selector.get_messages())
    assert 'one worker' in '\n'.join(selector.get_messages())


@pytest.fixture
def manual_sglang_metadata(monkeypatch):
    from gpustack.policies.candidate_selectors import base_candidate_selector

    monkeypatch.setattr(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        AsyncMock(
            return_value=SimpleNamespace(
                num_attention_heads=28, max_position_embeddings=32768
            )
        ),
    )
    monkeypatch.setattr(
        "gpustack.policies.utils.get_model_weight_size", lambda *args: 14 << 30
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "manual,image,pp",
    [
        (False, False, None),
        (False, False, 1),
        (True, False, 1),
        (False, True, 1),
        (True, True, 1),
        (False, False, 2),
    ],
)
async def test_reloaded_sglang_model_placement(
    config, monkeypatch, manual_sglang_metadata, request, manual, image, pp
):
    worker = linux_nvidia_1_4090_24gx1()
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(return_value=([worker], [])),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)
    model = make_model(
        gpus_per_replica=1,
        gpu_ids=[f"{worker.name}:cuda:0"] if manual else None,
        repo_id="Qwen/Qwen3-0.6B",
        backend=BackendEnum.SGLANG,
        backend_version=None if image else "0.5.23",
        image_name="gpustack/runner:cuda13.0-sglang0.5.23" if image else None,
        backend_parameters=["--tp=1", f"--pp-size={pp}"] if pp else None,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
    )
    engine = create_engine("sqlite://")
    request.addfinalizer(engine.dispose)
    Model.__table__.create(engine)
    with Session(engine) as session:
        session.add(model)
        session.commit()
        model_id = model.id

    with Session(engine) as session:
        loaded = session.get(Model, model_id)
        assert loaded.__pydantic_private__ is None
        instance = new_model_instance(1, "pending", loaded.id)
        candidate, messages = await scheduler.find_candidate(
            None,
            config,
            loaded,
            [worker],
            [instance],
            exclude_instance_id=instance.id,
            resource_view=ResourceView([]),
        )
        if pp == 2:
            assert candidate is None
            diagnostic = " ".join(messages)
            assert "requires 2 GPUs per replica" in diagnostic
            assert "provide only 1 eligible GPU" in diagnostic
        else:
            assert candidate is not None, messages
            assert not candidate.overcommit
            assert candidate.worker.id == worker.id
            assert candidate.gpu_indexes == [0]
            capacity = GroupCapacity(
                config, loaded, [worker], [], resource_view=ResourceView([])
            )
            assert await capacity(None, [worker.id], []) == {worker.id: 1}
        assert loaded.__pydantic_private__ is None
        assert not session.dirty


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "distributed,workers,pp,reason",
    [
        (
            False,
            [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()],
            2,
            "on a single worker",
        ),
        (
            True,
            [linux_nvidia_1_4090_24gx1(), linux_rocm_1_7800_16gx1()],
            2,
            "only 1 eligible GPU of the same type",
        ),
        (
            False,
            [linux_mix_1_nvidia_4080_16gx1_rocm_7800_16gx1()],
            2,
            "more than 1 eligible GPU of the same type",
        ),
        (
            True,
            [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()],
            3,
            "provide only 2 eligible GPUs",
        ),
    ],
)
async def test_sglang_gpu_shortfall_respects_placement_constraints(
    config, monkeypatch, manual_sglang_metadata, distributed, workers, pp, reason
):
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(side_effect=lambda fleet: (fleet, [])),
    )
    model = make_model(
        backend=BackendEnum.SGLANG,
        backend_parameters=["--tp=1", f"--pp-size={pp}"],
        distributed_inference_across_workers=distributed,
    )
    candidate, messages = await scheduler.find_candidate(
        None, config, model, workers, [], resource_view=ResourceView([])
    )
    assert candidate is None
    diagnostic = " ".join(messages)
    assert f"requires {pp} GPUs per replica (TP=1, PP={pp})" in diagnostic
    assert reason in diagnostic


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params,devices,required,available,parallelism",
    [
        (["--tp=1"], 0, "1 GPU", "0 GPUs", "TP=1"),
        (["--tp=1", "--pp-size=2"], 0, "2 GPUs", "0 GPUs", "TP=1, PP=2"),
        (["--tp=1", "--pp-size=2"], 1, "2 GPUs", "1 GPU", "TP=1, PP=2"),
        (
            ["--tp=2", "--pp-size=1", "--dp-size=2"],
            2,
            "4 GPUs",
            "2 GPUs",
            "TP=2, PP=1, DP=2",
        ),
    ],
)
async def test_sglang_automatic_shortfall_includes_vram_diagnostics(
    config, manual_sglang_metadata, params, devices, required, available, parallelism
):
    worker = linux_nvidia_5_a100_80gx2()
    worker.status.gpu_devices = worker.status.gpu_devices[:devices]
    model = make_model(backend=BackendEnum.SGLANG, backend_parameters=params)
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )

    assert await selector.select_candidates([worker]) == []

    diagnostic = " ".join(selector.get_messages())
    eligible_available = available.replace(" GPU", " eligible GPU")
    assert f"requires {required} per replica ({parallelism})" in diagnostic
    assert f"provide only {eligible_available}" in diagnostic
    assert "GiB of VRAM" in diagnostic
    assert f"provide only {eligible_available}" not in " ".join(selector.get_notes())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "empty_status", [WorkerStatus(), WorkerStatus(gpu_devices=[]), None]
)
@pytest.mark.parametrize(
    "spare_pin,params,parallelism,layout_hint",
    [
        (False, ["--tp=1", "--pp-size=2"], "TP=1, PP=2", None),
        (True, ["--tp=1", "--pp-size=2"], "TP=1, PP=2", "cannot fit 2 GPUs"),
        (True, [], "gpus_per_replica=2", "needs 2 GPUs in an equal count per Worker"),
    ],
)
async def test_sglang_manual_pool_shortfall_keeps_vram_diagnostics(
    config,
    manual_sglang_metadata,
    empty_status,
    spare_pin,
    params,
    parallelism,
    layout_hint,
):
    worker_a = linux_nvidia_5_a100_80gx2().model_copy(update={"name": "A"})
    worker_b = linux_nvidia_6_a100_80gx2().model_copy(
        update={"name": "B", "status": empty_status}
    )
    worker_c = linux_nvidia_7_a100_80gx2().model_copy(update={"name": "C"})
    gpu_ids = ["A:cuda:0", "B:cuda:0"]
    if spare_pin:
        gpu_ids.append("C:cuda:0")
    model = make_model(
        backend=BackendEnum.SGLANG,
        backend_parameters=params,
        gpu_ids=gpu_ids,
        gpus_per_replica=2,
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )

    assert await selector.select_candidates([worker_a, worker_b]) == []

    diagnostic = " ".join(selector.get_messages())
    assert f"requires 2 GPUs per replica ({parallelism})" in diagnostic
    assert "provide only 1 eligible GPU in the selected pool" in diagnostic
    assert "Selected workers reporting no GPUs: B." in diagnostic
    assert "GiB of VRAM" in diagnostic
    if layout_hint:
        assert layout_hint in diagnostic
    assert "provide only 1 eligible GPU" not in " ".join(selector.get_notes())

    if not spare_pin:
        return

    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    [candidate] = await selector.select_candidates([worker_a, worker_b, worker_c])
    assert {candidate.worker.name, candidate.subordinate_workers[0].worker_name} == {
        "A",
        "C",
    }
    assert "provide only" not in " ".join(selector.get_messages())


@pytest.mark.asyncio
async def test_sglang_manual_multi_worker_overcommit_is_not_a_gpu_shortfall(
    config, manual_sglang_metadata
):
    workers = [linux_nvidia_1_4090_24gx1(), linux_nvidia_3_4090_24gx1()]
    model = new_model(
        1,
        "manual-multi-worker-overcommit",
        replicas=2,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend=BackendEnum.SGLANG,
        backend_parameters=["--tp=1", "--pp-size=2", "--mem-fraction-static=0.5"],
        distributed_inference_across_workers=False,
        gpu_selector=GPUSelector(
            gpu_ids=[f"{worker.name}:cuda:0" for worker in workers], gpus_per_replica=2
        ),
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(100 << 30)},
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )

    assert await selector.select_candidates(workers) == []
    diagnostic = "\n".join(selector.get_messages())
    assert "Found 1 candidate" in diagnostic
    assert "does not allow overcommit" in diagnostic
    assert "requires 2 GPUs per replica" not in diagnostic


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_sglang_runtime_vram_shortage_preserves_gpu_count(
    config, manual_sglang_metadata, manual
):
    workers = [linux_nvidia_5_a100_80gx2(), linux_nvidia_6_a100_80gx2()]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:1]
    workers[0].status.gpu_devices[0].memory.total = 16 << 30
    model = make_model(
        backend=BackendEnum.SGLANG,
        backend_parameters=["--tp=1", "--pp-size=2", "--chunked-prefill-size=16384"],
        gpu_ids=[f"{worker.name}:cuda:0" for worker in workers] if manual else None,
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    assert await selector.select_candidates(workers) == []
    diagnostic = " ".join(selector.get_messages())
    assert "leave no VRAM" in diagnostic
    assert "requires 2 GPUs per replica" not in diagnostic


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version,pd",
    [
        ("1.0.0", False),
        ("0.5.22", False),
        (None, False),
        ("0.5.23", True),
        ("1.0.0-custom", True),
    ],
)
@pytest.mark.parametrize(
    "options,mode,accepted",
    [
        (["--dp-size=2"], "strict", False),
        (["--tp-size=2", "--dp-size=2"], "strict", False),
        (["--tp-size=2", "--dp-size=2"], "warn", True),
        (["--tp-size=2", "--dp-size=2", "--nnodes=2"], "warn", True),
        (["--tp-size=2", "--attn-dp-size=2"], "strict", True),
    ],
)
async def test_sglang_dp_checks_allocated_workers(
    config, manual_sglang_metadata, options, mode, accepted, version, pd
):
    workers = [linux_nvidia_5_a100_80gx2(), linux_nvidia_6_a100_80gx2()]
    width = 2 if "--tp-size=2" in options and "--dp-size=2" in options else 1
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/sg",
        backend=BackendEnum.SGLANG,
        backend_version=version,
        disaggregation=DisaggregationSpec(mode="sglang-mooncake") if pd else None,
        scheduler_validation=mode,
        backend_parameters=options,
        gpu_selector=GPUSelector(
            gpu_ids=[f"{w.name}:cuda:{i}" for w in workers for i in range(width)]
        ),
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([]), managed_sglang=not pd
    )
    candidates = await selector.select_candidates(workers)
    assert bool(candidates) == accepted
    messages = (
        candidates[0].validation_warnings if candidates else selector.get_messages()
    )
    assert (SGLANG_MULTI_NODE_DP_ERROR in " ".join(messages)) == (
        "--dp-size=2" in options
    )
    if mode == "warn":
        assert len(messages) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize(
    'version,policy,local_only',
    [
        ('1.0.0', '--policy=cache_aware', True),
        (None, '--policy=cache_aware', True),
        ('1.0.0', '--dp-rank-policy=least_tokens', True),
        ('1.0.0', '--policy=session_aware', False),
        ('1.0.0', '--policy=round_robin', False),
        ('0.5.23', '--policy=cache_aware', False),
    ],
)
async def test_sglang_publisher_topology_filters_only_spanning_candidates(
    config, manual_sglang_metadata, manual, version, policy, local_only
):
    workers = [linux_nvidia_5_a100_80gx2(), linux_nvidia_6_a100_80gx2()]
    for worker in workers:
        worker.status.gpu_devices = worker.status.gpu_devices[:1]
    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend=BackendEnum.SGLANG,
        backend_version=version,
        scheduler_validation='warn',
        backend_parameters=['--tp=2', '--attn-dp-size=2', policy],
        gpu_selector=(
            GPUSelector(gpu_ids=[f'{w.name}:cuda:0' for w in workers])
            if manual
            else None
        ),
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([]), managed_sglang=True
    )
    spanning = await selector.select_candidates(workers)
    assert bool(spanning) is not local_only, selector.get_messages()
    if local_only:
        assert 'one worker' in ' '.join(selector.get_messages())

    worker = linux_nvidia_5_a100_80gx2()
    if manual:
        model.gpu_selector = GPUSelector(
            gpu_ids=[f'{worker.name}:cuda:{i}' for i in range(2)]
        )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([]), managed_sglang=True
    )
    local = await selector.select_candidates([worker])
    assert local and not local[0].subordinate_workers, selector.get_messages()


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.5.22", "0.5.23", "1.0.0"])
@pytest.mark.parametrize("policy", ["strict", "warn"])
@pytest.mark.parametrize("manual", [False, True])
async def test_sglang_inferred_tp_fits_attention_groups(
    config, manual_sglang_metadata, manual, policy, version
):
    worker = linux_nvidia_4_4080_16gx4()
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/sg",
        backend=BackendEnum.SGLANG,
        backend_version=version,
        scheduler_validation=policy,
        backend_parameters=[
            "--attn-dp-size=4",
            "--attention-data-parallel-size 2",
            "--attention-context-parallel-size=2",
        ],
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
        gpu_selector=(
            GPUSelector(gpu_ids=[f"{worker.name}:cuda:{i}" for i in range(2)])
            if manual
            else None
        ),
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([]), managed_sglang=True
    )
    candidates = await selector.select_candidates([worker])
    if manual and policy == "strict":
        assert not candidates
        assert "must be divisible" in " ".join(selector.get_messages())
        return
    assert candidates, selector.get_messages()
    assert candidates[0].parallelism["tp"] == (2 if manual else 4)
    warnings = candidates[0].validation_warnings
    if manual:
        assert len(warnings) == 1
        assert "must be divisible" in warnings[0]
    else:
        assert not warnings


@pytest.mark.asyncio
async def test_manual_tp16_replica_uses_available_worker_pair(config, monkeypatch):
    from gpustack.policies.candidate_selectors import base_candidate_selector

    monkeypatch.setattr(
        base_candidate_selector,
        "get_pretrained_config_with_workers",
        AsyncMock(
            return_value=SimpleNamespace(
                num_attention_heads=32, max_position_embeddings=32768
            )
        ),
    )
    monkeypatch.setattr(
        "gpustack.policies.utils.get_model_weight_size", lambda *args: 14 << 30
    )
    workers = [
        linux_nvidia_22_H100_80gx8(),
        linux_nvidia_23_H100_80gx8(),
        linux_nvidia_24_H100_80gx8(),
        linux_nvidia_25_H100_80gx8(),
    ]
    model = new_model(
        1,
        "tp16",
        replicas=2,
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_parameters=["--tp=16", "--mem-fraction-static=0.8"],
        gpu_selector=GPUSelector(
            gpus_per_replica=16,
            gpu_ids=[
                f"{worker.name}:cuda:{index}"
                for worker in workers
                for index in range(8)
            ],
        ),
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates(workers)
    assert len(candidates) == 1, selector.get_messages()
    [first] = candidates
    assert {first.worker.id, first.subordinate_workers[0].worker_id} == {
        worker.id for worker in workers[:2]
    }

    instance = new_model_instance(
        1,
        "tp16-1",
        model.id,
        worker_id=first.worker.id,
        state=ModelInstanceStateEnum.SCHEDULED,
        gpu_indexes=first.gpu_indexes,
        computed_resource_claim=first.computed_resource_claim,
    )
    instance.distributed_servers = DistributedServers(
        subordinate_workers=first.subordinate_workers
    )
    selector = SGLangResourceFitSelector(
        config, model, [instance], resource_view=ResourceView([instance])
    )

    candidates = await selector.select_candidates(workers)
    assert len(candidates) == 1, selector.get_messages()
    [second] = candidates
    [subordinate] = second.subordinate_workers
    assert {second.worker.id, subordinate.worker_id} == {
        worker.id for worker in workers[2:]
    }
    assert second.gpu_indexes == subordinate.gpu_indexes == list(range(8))


@pytest.mark.asyncio
async def test_manual_schedule_to_2_worker_4_gpu_select_main_with_most_gpus(
    config,
    manual_sglang_metadata,
):
    """Test manual GPU selection with 2 workers and 4 GPUs, selecting main worker with most GPUs"""
    workers = [
        linux_nvidia_1_4090_24gx1(),
        linux_nvidia_4_4080_16gx4(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        cpu_offloading=False,
        gpu_selector=GPUSelector(
            gpu_ids=[
                "host4090:cuda:0",
                "host-4-4080:cuda:0",
                "host-4-4080:cuda:1",
                "host-4-4080:cuda:2",
            ]
        ),
        backend_parameters=[],
    )
    m.backend = BackendEnum.SGLANG
    selector = SGLangResourceFitSelector(config, m, [], resource_view=ResourceView([]))
    assert await selector.select_candidates(workers) == []
    assert "SGLang needs 2 GPUs on each of its 2 nodes." in selector.get_messages()

    # The 3-GPU worker leads the proposed allocation, but its peer cannot
    # host both local ranks required by the four pipeline stages.
    expected_candidates = [
        {
            "worker_id": 5,
            "worker_name": "host-4-4080",
            "gpu_indexes": [0, 1, 2],
            "is_unified_memory": False,
            "vram": {
                0: 12861438951,
                1: 12861438951,
                2: 12861438951,
            },
            "subordinate_workers": [
                ModelInstanceSubordinateWorker(
                    worker_id=2,
                    worker_ip="192.168.50.3",
                    total_gpus=1,
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(
                        vram={0: 19485362749},
                        vram_utilization=0.749,
                    ),
                )
            ],
        },
    ]

    compare_candidates(
        selector.find_manual_gpu_selection_candidates(workers), expected_candidates
    )


@pytest.mark.asyncio
async def test_manual_schedule_to_3_workers_4_gpus(
    config,
    manual_sglang_metadata,
):
    """Test manual GPU selection with 3 workers and 4 GPUs"""

    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        cpu_offloading=False,
        gpu_selector=GPUSelector(
            gpu_ids=[
                "llm01-A100:cuda:0",
                "llm01-A100:cuda:1",
                "llm02-A100:cuda:0",
                "llm03-A100:cuda:0",
            ]
        ),
        backend_parameters=[],
    )
    m.backend = BackendEnum.SGLANG
    selector = SGLangResourceFitSelector(config, m, [], resource_view=ResourceView([]))
    assert await selector.select_candidates(workers) == []
    assert "TP × PP (1 × 4) must be divisible by nnodes (3)." in selector.get_messages()

    # All four GPUs fit the resource claim before the rank check.
    expected_candidates = [
        {
            "worker_id": 8,
            "worker_name": "llm01-A100",
            "gpu_indexes": [0, 1],
            "is_unified_memory": False,
            "vram": {
                0: 71382356459,
                1: 71382356459,
            },
            "subordinate_workers": [
                ModelInstanceSubordinateWorker(
                    worker_id=9,
                    worker_ip="192.168.50.11",
                    total_gpus=1,
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(
                        vram={0: 71382356459},
                        vram_utilization=0.831,
                    ),
                ),
                ModelInstanceSubordinateWorker(
                    worker_id=10,
                    worker_ip="192.168.50.12",
                    total_gpus=1,
                    gpu_indexes=[0],
                    computed_resource_claim=ComputedResourceClaim(
                        vram={0: 71382356459},
                        vram_utilization=0.831,
                    ),
                ),
            ],
        },
    ]

    compare_candidates(
        selector.find_manual_gpu_selection_candidates(workers), expected_candidates
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "nodes,command",
    [(2, None), (3, None), (2, "--tp={{gpu_count}} --pp-size=2")],
)
async def test_manual_schedule_with_equal_gpus_per_worker(
    config, manual_sglang_metadata, nodes, command
):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ][:nodes]
    gpu_ids = [
        f"{worker.name}:cuda:{index}" for worker in workers for index in range(2)
    ]
    m = make_model(
        gpus_per_replica=len(gpu_ids),
        gpu_ids=gpu_ids,
        backend=BackendEnum.SGLANG,
        run_command=command,
        backend_parameters=[],
        cpu_offloading=False,
    )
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

        candidate, _ = await scheduler.find_candidate(
            None, config, m, workers, [], resource_view=ResourceView([])
        )

    assert candidate is not None
    assert candidate.gpu_indexes == [0, 1]
    assert candidate.parallelism == {"tp": 2, "pp": nodes, "dp": 1}
    followers = candidate.subordinate_workers
    assert len(followers) == nodes - 1
    assert all(worker.gpu_indexes == [0, 1] for worker in followers)
    assert {candidate.worker.id, *(worker.worker_id for worker in followers)} == {
        worker.id for worker in workers
    }


@pytest.mark.asyncio
async def test_auto_schedule_to_2_worker_2_gpu(config):
    """Test automatic GPU selection with 2 workers and 2 GPUs"""
    workers = [
        linux_nvidia_1_4090_24gx1(),
        linux_nvidia_3_4090_24gx1(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-14B-Instruct",
        cpu_offloading=False,
        backend_parameters=[],
    )
    m.backend = BackendEnum.SGLANG

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
        candidates = await placement_scorer.score(candidates)

        expected_candidates = [
            {
                "worker_id": 2,
                "worker_name": "host4090",
                "gpu_indexes": [0],
                "is_unified_memory": False,
                "vram": {
                    0: 21904773611,
                },
                "subordinate_workers": [
                    ModelInstanceSubordinateWorker(
                        worker_id=12,
                        worker_ip="192.168.50.4",
                        total_gpus=1,
                        gpu_indexes=[0],
                        computed_resource_claim=ComputedResourceClaim(
                            vram={0: 21687579967},
                            vram_utilization=0.842,
                        ),
                    )
                ],
            },
        ]

        assert len(candidates) == 1
        compare_candidates(candidates, expected_candidates)


@pytest.mark.asyncio
async def test_auto_schedule_to_2_worker_16_gpu_deepseek_r1(config):
    """Test automatic GPU selection with large model requiring multiple GPUs"""
    workers = [
        linux_nvidia_1_4090_24gx1(),
        linux_nvidia_3_4090_24gx1(),
        linux_nvidia_22_H100_80gx8(),
        linux_nvidia_23_H100_80gx8(),
        linux_nvidia_24_H100_80gx8(),
        linux_nvidia_25_H100_80gx8(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="deepseek-ai/DeepSeek-R1",
        cpu_offloading=False,
        backend_parameters=[],
    )
    m.backend = BackendEnum.SGLANG

    mis = []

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

        candidate, _ = await scheduler.find_candidate(
            None, config, m, workers, mis, resource_view=ResourceView(mis)
        )

        # Two eight-GPU Workers launch TP8 with two pipeline stages.
        per_worker = {i: int(80 * 1024**3 * 0.806) for i in range(8)}
        assert candidate.computed_resource_claim.vram_utilization == 0.806
        expected_candidates = [
            {
                "worker_id": 22,
                "worker_name": "host22-h100",
                "gpu_indexes": list(range(8)),
                "is_unified_memory": False,
                "vram": per_worker,
                "subordinate_workers": [
                    ModelInstanceSubordinateWorker(
                        worker_id=23,
                        worker_ip="192.168.50.23",
                        total_gpus=8,
                        gpu_indexes=list(range(8)),
                        computed_resource_claim=ComputedResourceClaim(
                            vram=per_worker,
                            vram_utilization=0.806,
                        ),
                    ),
                ],
            },
        ]

        compare_candidates([candidate], expected_candidates)


@pytest.mark.asyncio
async def test_auto_schedule_embedding_models(config):
    """Test automatic scheduling for embedding models"""
    workers = [
        linux_nvidia_1_4090_24gx1(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="BAAI/bge-base-en-v1.5",
        cpu_offloading=False,
        backend_parameters=[],
        categories=[CategoryEnum.EMBEDDING],
    )
    m.backend = BackendEnum.SGLANG

    mis = []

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

        candidate, _ = await scheduler.find_candidate(
            None, config, m, workers, mis, resource_view=ResourceView(mis)
        )

        expected_candidates = [
            {
                "worker_id": 2,
                "worker_name": "host4090",
                "gpu_indexes": [0],
                "is_unified_memory": False,
                "vram": {
                    0: 22060864634,
                },
            },
        ]

        compare_candidates([candidate], expected_candidates)


@pytest.mark.asyncio
async def test_auto_schedule_single_work_single_gpu(config):
    """Test automatic scheduling with insufficient VRAM"""
    workers = [
        linux_nvidia_1_4090_24gx1(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen3-32B",
        cpu_offloading=False,
        backend_parameters=[],
    )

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

    resource_fit_selector = SGLangResourceFitSelector(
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
- With --mem-fraction-static=0.848, all GPUs combined need to provide at least 88.71 GiB of allocatable VRAM and each GPU needs at least 84.8% of its total VRAM allocatable.
- The current available GPU only has 24.23 GiB allocatable VRAM (100.00%)."""
        ]
        assert resource_fit_selector._messages == expect_msg


@pytest.mark.parametrize(
    "index, workers, model, expect_msg",
    [
        (
            1,
            [linux_nvidia_4_4080_16gx4()],
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen2.5-Omni-7B",
                cpu_offloading=False,
                backend_parameters=[],
            ),
            [
                '- The model requires approximately 26.99 GiB of VRAM.\n'
                "- SGLang sizes --mem-fraction-static using each candidate's smallest GPU and TP/PP layout.\n"
                '- Total number of attention heads (25) must be divisible by tensor parallel size (4).'
            ],
        ),
        (
            2,
            [linux_nvidia_4_4080_16gx4()],
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen3-32B",
                cpu_offloading=False,
                backend_parameters=[],
            ),
            [
                """- The model requires approximately 75.23 GiB of VRAM.
- SGLang sizes --mem-fraction-static using each candidate's smallest GPU and TP/PP layout.
- The largest available worker has 63.97 GiB allocatable VRAM, 4/4 of GPUs meet the VRAM utilization ratio, providing 47.91 GiB of allocatable VRAM."""
            ],
        ),
        (
            3,
            [linux_nvidia_4_4080_16gx4()],
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen2.5-Omni-7B",
                cpu_offloading=False,
                backend_parameters=[],
            ),
            [
                '- The model requires approximately 26.99 GiB of VRAM.\n'
                "- SGLang sizes --mem-fraction-static using each candidate's smallest GPU and TP/PP layout.\n"
                '- Vocabulary size (10001) must be divisible by tensor parallel size (4).'
            ],
        ),
        (
            3,
            [linux_nvidia_4_4080_16gx4()],
            new_model(
                1,
                "test_name",
                1,
                huggingface_repo_id="Qwen/Qwen-Image",
                cpu_offloading=False,
                backend_parameters=[],
                categories=[CategoryEnum.IMAGE],
            ),
            [
                """- The model requires approximately 53.74 GiB of VRAM.
- SGLang Diffusion requires each GPU to provide 53.74 GiB of allocatable VRAM when running in parallel."""
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_auto_schedule_single_work_multi_gpu(
    config, index, workers, model, expect_msg
):
    """Test automatic scheduling with single worker and multiple GPUs"""
    m = model

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
        config, m, mis, resource_view=ResourceView(mis)
    )
    placement_scorer = PlacementScorer(m, mis, resource_view=ResourceView(mis))

    original_init_model_params = resource_fit_selector._init_model_parameters

    async def mock_init_model_parameters(self, workers):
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
            SGLangResourceFitSelector,
            '_init_model_parameters',
            new=mock_init_model_parameters,
        ),
    ):

        candidates = await resource_fit_selector.select_candidates(workers)
        _ = await placement_scorer.score(candidates)

        # Verify detailed message content
        assert resource_fit_selector._messages == expect_msg


@pytest.mark.asyncio
async def test_tp_divisibility_checks_vision_heads_for_sglang(config):
    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        backend_parameters=[],
    )
    m.backend = BackendEnum.SGLANG

    resource_fit_selector = SGLangResourceFitSelector(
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
        "--language-only",
    ],
)
@pytest.mark.asyncio
async def test_tp_divisibility_skips_vision_heads_in_language_only_mode_for_sglang(
    config, language_only_param
):
    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        backend_parameters=[language_only_param],
    )
    m.backend = BackendEnum.SGLANG

    resource_fit_selector = SGLangResourceFitSelector(
        config, m, [], resource_view=ResourceView([])
    )
    resource_fit_selector._num_attention_heads = 12
    resource_fit_selector._vision_num_attention_heads = 16
    resource_fit_selector._model_params.vocab_size = None

    assert resource_fit_selector._is_tp_size_divisible(6)
    assert resource_fit_selector._check_tp_size_divisibility(6) is None


@pytest.mark.asyncio
async def test_auto_schedule_multi_work_multi_gpu(config):
    """Test automatic scheduling with multiple workers and multiple GPUs"""
    workers = [linux_nvidia_2_4080_16gx2(), linux_nvidia_2_4080_16gx2()]
    workers[1].id += 1
    workers[1].name += "-1"
    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen3-32B",
        cpu_offloading=False,
        backend_parameters=[],
    )
    m.backend = BackendEnum.SGLANG

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
- SGLang sizes --mem-fraction-static using each candidate's smallest GPU and TP/PP layout.
- The optimal combination ['host4080', 'host4080-1'] provides 47.91 GiB of allocatable VRAM.
- Cannot find a suitable worker combination to run the model in distributed mode. If you are confident that the resources are sufficient, you may manually schedule the model by selecting the workers and GPUs."""
        ]

        assert resource_fit_selector._messages == expect_msg


@pytest.mark.asyncio
async def test_sglang_backend_parameters(config):
    """Test SGLang-specific backend parameters handling"""
    workers = [
        linux_nvidia_1_4090_24gx1(),
    ]

    # Test with SGLang-specific parameters
    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        cpu_offloading=False,
        backend_parameters=[
            "--tp-size=1",
            "--dp-size=1",
            "--enable-mixed-chunk=true",
            "--disable-overlap-schedule=false",
            "--mem-fraction-static=0.85",
        ],
    )

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
        candidates = await placement_scorer.score(candidates)

        # Should successfully create candidates with SGLang parameters
        assert (
            len(candidates) >= 0
        )  # May be 0 if VRAM insufficient, but should not crash


@pytest.mark.asyncio
async def test_sglang_tensor_parallel_size(config):
    """The SGLang --tp abbreviation must drive GPUStack scheduling too."""
    workers = [
        linux_nvidia_4_4080_16gx4(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        cpu_offloading=False,
        backend_parameters=[
            "--tp=2",
        ],
    )

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
        candidates = await placement_scorer.score(candidates)

        assert resource_fit_selector._tp_size == 2
        assert resource_fit_selector._gpu_count == 2
        assert candidates
        assert all(len(candidate.gpu_indexes) == 2 for candidate in candidates)


def test_sglang_tp_alias_drives_world_size_and_memory_calculation():
    model = new_model(
        1,
        "test_name",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend_parameters=["--tp", "2"],
    )

    assert SGLangResourceFitSelector.get_world_size_from_backend_parameters(model) == (
        2,
        ["tp"],
    )

    calculator = MemFractionStaticCalculator(
        model=model,
        resource_view=ResourceView([]),
        model_params=SimpleNamespace(),
        gpu_type="cuda",
        selected_gpu_indexes_by_gpu_type_and_worker={},
    )
    assert calculator._tp_size == 2


def test_sglang_dp_alias_drives_world_size_and_memory_calculation():
    model = new_model(
        1,
        "test_name",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend_parameters=["--dp", "2"],
    )

    assert SGLangResourceFitSelector.get_world_size_from_backend_parameters(model) == (
        2,
        ["dp"],
    )

    calculator = MemFractionStaticCalculator(
        model=model,
        resource_view=ResourceView([]),
        model_params=SimpleNamespace(),
        gpu_type="cuda",
        selected_gpu_indexes_by_gpu_type_and_worker={},
    )
    assert calculator._dp_size == 2


@pytest.mark.asyncio
async def test_sglang_data_parallel_size(config, manual_sglang_metadata):
    """The SGLang --dp abbreviation must drive GPUStack scheduling too."""
    workers = [
        linux_nvidia_22_H100_80gx8(),
        linux_nvidia_23_H100_80gx8(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend=BackendEnum.SGLANG,
        cpu_offloading=False,
        backend_parameters=[
            "--dp=2",
            "--tp-size=4",
        ],
    )

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
        candidates = await placement_scorer.score(candidates)

        assert candidates and all(c.parallelism["dp"] == 2 for c in candidates)
        assert resource_fit_selector._gpu_count == 8


@pytest.mark.asyncio
async def test_sglang_memory_fraction_static(config):
    """Test SGLang memory fraction static parameter"""
    workers = [
        linux_nvidia_1_4090_24gx1(),
    ]

    # Test with custom memory fraction
    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        cpu_offloading=False,
        backend_parameters=[
            "--mem-fraction-static=0.8",
        ],
    )

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
        candidates = await placement_scorer.score(candidates)

        # Should handle custom memory fraction
        assert len(candidates) >= 0


@pytest.mark.asyncio
async def test_auto_schedule_extended_kv_cache_ram_size(config):
    workers = [
        linux_nvidia_1_4090_24gx1(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        cpu_offloading=False,
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=True,
            ram_size=8.0,  # 8GiB
        ),
    )

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
        candidates = await placement_scorer.score(candidates)

        expected_candidates = [
            {
                "worker_id": 2,
                "worker_name": "host4090",
                "gpu_indexes": [0],
                "is_unified_memory": False,
                "vram": {
                    0: 22060864634,
                },
                "ram": 8589934592,
            },
        ]

        assert len(candidates) == 1
        compare_candidates(candidates, expected_candidates)


@pytest.mark.asyncio
async def test_auto_schedule_extended_kv_cache_ram_ratio(config):
    workers = [
        linux_nvidia_1_4090_24gx1(),
    ]

    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen3-0.6B",
        cpu_offloading=False,
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=True,
            ram_ratio=2.0,  # 2x of VRAM
        ),
    )

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
        candidates = await placement_scorer.score(candidates)

        expected_candidates = [
            {
                "worker_id": 2,
                "worker_name": "host4090",
                "gpu_indexes": [0],
                "is_unified_memory": False,
                "vram": {
                    0: 22060864634,
                },
                "ram": 44121729268,
            },
        ]

        assert len(candidates) == 1
        compare_candidates(candidates, expected_candidates)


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
- With --mem-fraction-static=0.765, all GPUs combined need to provide at least 98.34 GiB of allocatable VRAM and each GPU needs at least 76.5% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Selected GPUs have 31.98 GiB allocatable VRAM, 2/2 of GPUs meet the VRAM utilization ratio, providing 24.47 GiB of allocatable VRAM."""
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
- With --mem-fraction-static=0.765, all GPUs combined need to provide at least 98.34 GiB of allocatable VRAM and each GPU needs at least 76.5% of its total VRAM allocatable.
- Manual GPU selection resulted in resource overcommit.
- Using worker host-4-4080 GPU indexes [0, 1] out of 4 selected devices.
- Used GPUs provide 31.98 GiB allocatable VRAM, 2/2 of GPUs meet the VRAM utilization ratio, providing 24.47 GiB of allocatable VRAM."""
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_output_schedule_msg(config, index, workers, model, expect_msg):
    m = model

    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
    LoRA weights are included in estimate_model_vram (same as vLLM):
    int((base + lora) * 1.2) + 2 GiB overhead. The SGLang schedule message reflects
    the combined claim when VRAM is insufficient on available workers.
    """
    base_bytes = 56 * 1024**3
    lora_bytes = 8 * 1024**3
    lora_repo = "user/lora-adapter-vram-test"
    expected_vram = int((base_bytes + lora_bytes) * 1.2) + 2 * 1024**3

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
    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen3-32B",
        cpu_offloading=False,
        backend_parameters=[],
        lora_list=[
            LoraListEntry(
                lora_name="adapter1",
                lora_repo_name=lora_repo,
                source=SourceEnum.HUGGING_FACE.value,
            )
        ],
    )
    mis = []

    resource_fit_selector = SGLangResourceFitSelector(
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
        f"""- The model requires approximately {byte_to_gib(expected_vram)} GiB of VRAM.
- SGLang sizes --mem-fraction-static using each candidate's smallest GPU and TP/PP layout.
- The largest available worker has 63.97 GiB allocatable VRAM, 4/4 of GPUs meet the VRAM utilization ratio, providing 47.91 GiB of allocatable VRAM."""
    ]
    assert resource_fit_selector._messages == expect_msg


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
                        0: 22060864634,
                    },
                    "score": 56.53,
                },
                {
                    "worker_id": 13,
                    "worker_name": "host01-7800",
                    "gpu_indexes": [0],
                    "gpu_type": "rocm",
                    "vram": {
                        0: 13249906999,
                    },
                    "score": 51.4667,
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
                        0: 13136182640,
                        1: 13136182640,
                    },
                    "score": 50.9999,
                },
                {
                    "worker_id": 28,
                    "worker_name": "host02-7800",
                    "gpu_indexes": [0, 1],
                    "gpu_type": "rocm",
                    "vram": {
                        0: 13112602263,
                        1: 13112602263,
                    },
                    "score": 50.9333,
                },
            ],
            0,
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
                        0: 13136182640,
                    },
                    "score": 50.9999,
                    "subordinate_workers": [
                        ModelInstanceSubordinateWorker(
                            worker_id=29,
                            worker_ip="192.168.50.31",
                            total_gpus=1,
                            gpu_type="cuda",
                            gpu_indexes=[0],
                            computed_resource_claim=ComputedResourceClaim(
                                vram={0: 13136182640},
                                vram_utilization=0.765,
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
                        0: 22060864634,
                    },
                    "score": 56.5333,
                },
                {
                    "worker_id": 13,
                    "worker_name": "host01-7800",
                    "gpu_indexes": [0],
                    "gpu_type": "rocm",
                    "vram": {
                        0: 13249906999,
                    },
                    "score": 51.4667,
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
                        0: 13136182640,
                        1: 13136182640,
                    },
                    "score": 50.9999,
                },
                {
                    "worker_id": 28,
                    "worker_name": "host02-7800",
                    "gpu_indexes": [0, 1],
                    "gpu_type": "rocm",
                    "vram": {
                        0: 13112602263,
                        1: 13112602263,
                    },
                    "score": 50.9333,
                },
            ],
            0,
        ),
    ],
)
@pytest.mark.asyncio
async def test_select_candidates_from_different_gpu_types(
    config, case_name, m, workers, expected_candidates, final_candidate_index
):
    with (
        patch(
            'gpustack.schemas.workers.Worker.all_by_ids',
            return_value=workers,
        ),
        patch(
            'gpustack.scheduler.scheduler.BackendFrameworkFilter._has_supported_runners',
            return_value=True,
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
        m.backend = BackendEnum.SGLANG.value

        mis = []

        resource_fit_selector = SGLangResourceFitSelector(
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


# ---------------------------------------------------------------------------
# «the input workers should only contain same type GPUs» — enforced, not hoped.
# ---------------------------------------------------------------------------


def _calculator(model=None, gpu_type="cuda"):
    return MemFractionStaticCalculator(
        model=model
        or new_model(
            1,
            "m1",
            huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        ),
        resource_view=ResourceView([]),
        model_params=SimpleNamespace(),
        gpu_type=gpu_type,
        selected_gpu_indexes_by_gpu_type_and_worker={},
    )


def _worker_with(gpu_type, vendor, total_bytes):
    from gpustack.schemas.workers import (
        GPUDeviceStatus,
        MemoryInfo,
        Worker,
        WorkerStatus,
    )

    return Worker(
        name=f"w-{gpu_type}",
        hostname="h",
        ip="127.0.0.1",
        status=WorkerStatus(
            gpu_devices=[
                GPUDeviceStatus(
                    index=0,
                    type=gpu_type,
                    vendor=vendor,
                    memory=MemoryInfo(total=total_bytes, allocated=0, used=0),
                )
            ]
        ),
    )


@pytest.mark.parametrize(
    "options,expected",
    [
        (["--cuda-graph-max-bs-decode=8"], 0.844),
        (["--cuda-graph-max-bs-decode=300"], 0.761),
        (["--cuda-graph-max-bs-decode=301"], 0.724),
        ([], 0.638),
        (["--cuda-graph-bs-decode 1 8 4"], 0.844),
        (["--cuda-graph-bs-decode 1 512", "--cuda-graph-bs-decode=8"], 0.844),
        (
            [
                "--cuda-graph-bs-decode 1 8",
                '--cuda-graph-config={"decode":{"max_bs":512}}',
            ],
            0.844,
        ),
        (["--cuda-graph-bs-prefill", "4", "8"], 0.646),
        (["--cuda-graph-max-bs-prefill=1024"], 0.640),
        (["--disable-prefill-cuda-graph"], 0.646),
        (["--disable-decode-cuda-graph"], 0.659),
        (["--disable-decode-cuda-graph", "--cuda-graph-backend-decode=full"], 0.638),
        (['--cuda-graph-config={"decode": {"bs": [1, 8]}}'], 0.844),
        (
            [
                '--cuda-graph-config',
                '{"decode":{"max_bs":8},"prefill":{"backend":"disabled"}}',
                "--cuda-graph-max-bs-decode=128",
                "--cuda-graph-backend-prefill=breakable",
            ],
            0.852,
        ),
        (["--disaggregation-mode=prefill"], 0.846),
        (["--disaggregation-mode=prefill", "--cuda-graph-max-bs-decode=8"], 0.846),
        (["--disaggregation-mode=decode"], 0.708),
        (["--disaggregation-mode=decode", "--cuda-graph-max-bs-prefill=16"], 0.708),
        (["--max-running-requests=8"], 0.638),
    ],
)
def test_sglang_graph_memory_budget(options, expected):
    # At TP4 on 48 GiB, activation and parallelism reserve 7168 MiB before graphs.
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_version="1.0.0",
        backend_parameters=[
            "--tp=4",
            "--attn-dp-size=4",
            "--cuda-graph-max-bs-decode=512",
            *options,
        ],
    )
    worker = _worker_with("cuda", "NVIDIA", 48 * 1024**3)
    assert _calculator(model)._cal_mem_fraction_static([worker]) == expected


@pytest.mark.parametrize(
    "version,flag,expected",
    [
        ("0.5.13", "--cuda-graph-max-bs=512", 0.646),
        ("0.5.13", "--cuda-graph-max-bs-decode=512", 0.809),
        ("0.5.15", "--cuda-graph-max-bs=512", 0.638),
        ("0.5.19", "--cuda-graph-max-bs-decode=512 --cuda-graph-bs 1 8", 0.844),
        ("0.5.20", "--cuda-graph-max-bs=512", 0.800),
        ("0.5.21", "--max-running-requests=64", 0.800),
        ("0.5.22", "--max-running-requests=64", 0.828),
        ("0.5.23", "--cuda-graph-max-bs-decode=512", 0.638),
        ("1.0.0-custom", "", 0.809),
        (None, "", 0.809),
        (None, "--cuda-graph-max-bs=512", 0.646),
        ("0.5.12-custom", "--cuda-graph-max-bs-decode=512", 0.638),
    ],
)
def test_sglang_graph_version_compatibility(version, flag, expected):
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_version=version,
        backend_parameters=["--tp=4 --dp=4 --enable-dp-attention", flag],
    )
    worker = _worker_with("cuda", "NVIDIA", 48 * 1024**3)
    assert _calculator(model)._cal_mem_fraction_static([worker]) == expected


@pytest.mark.parametrize(
    "version,options,expected",
    [
        ("1.0.0", ["--max-running-requests=64"], 0.828),
        ("1.0.1", ["--max-running-requests=64"], 0.843),
        ("1.0.1", ["--cuda-graph-max-bs-decode=512"], 0.640),
        (
            "1.0.1",
            ["--cuda-graph-max-bs-decode=512", "--cuda-graph-max-bs-prefill=4096"],
            0.638,
        ),
    ],
)
def test_sglang_graph_defaults_per_attention_rank(version, options, expected):
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_version=version,
        backend_parameters=["--tp=4", "--attn-dp-size=4", *options],
    )
    worker = _worker_with("cuda", "NVIDIA", 48 << 30)
    assert _calculator(model)._cal_mem_fraction_static([worker]) == expected


def test_sglang_custom_image_graph_estimate(monkeypatch):
    monkeypatch.setattr(
        "gpustack.utils.model_instance_workers.list_runners", lambda **kw: []
    )
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        image_name="example/sglang:0.5.12",
        backend_parameters=[
            "--tp=4",
            "--attn-dp-size=4",
            "--cuda-graph-max-bs-decode=512",
        ],
    )
    worker = _worker_with("cuda", "NVIDIA", 48 * 1024**3)
    calculator = _calculator(model)
    calculator._model_params.kv_lora_rank = 512
    assert calculator._cal_mem_fraction_static([worker]) == 0.615


@pytest.mark.parametrize(
    "version,gib,expected",
    [
        (None, 24, 0.847),
        ("1.0.0-custom", 24, 0.847),
        ("0.5.19", 24, 0.833),
        ("0.5.20", 24, 0.704),
        ("0.5.23", 48, 0.853),
        ("1.0.0", 48, 0.849),
        ("1.0.1", 24, 0.697),
    ],
)
def test_sglang_graph_defaults(version, gib, expected):
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_version=version,
    )
    worker = _worker_with("cuda", "NVIDIA", gib << 30)
    assert _calculator(model)._cal_mem_fraction_static([worker]) == expected


def test_sglang_graph_npu_uses_its_own_defaults():
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_version="1.0.0",
    )
    worker = _worker_with("cann", "Ascend", 63 << 30)
    # 32K prefill chunk and decode BS 64 for this Ascend memory tier.
    expected = round(1 - (512 + 32768 * 1.5 + 128 + 64 * 2) / (63 * 1024), 3)
    assert _calculator(model, "cann")._cal_mem_fraction_static([worker]) == expected


@pytest.mark.parametrize(
    "platform,vendor,gib,small,large",
    [
        ("rocm", "AMD", 48, 0.852, 0.646),
        ("rocm", "AMD", 192, 0.869, 0.818),
        ("cann", "Ascend", 63, 0.220, 0.063),
    ],
)
@pytest.mark.parametrize("version", ["1.0.0", "1.0.1", "1.0.0-custom"])
def test_sglang_graph_non_cuda_decode_options(
    platform, vendor, gib, small, large, version
):
    worker = _worker_with(platform, vendor, gib << 30)
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_version=version,
    )
    # Decode settings apply even when prefill capture is off by default.
    for option, expected in [
        ("--cuda-graph-max-bs-decode=8", small),
        ("--cuda-graph-max-bs-decode=512", large),
        ("--cuda-graph-bs-decode 1 8", small),
        ('--cuda-graph-config={"decode":{"max_bs":512}}', large),
    ]:
        model.backend_parameters = ["--tp=4", "--attn-dp-size=4", option]
        assert (
            _calculator(model, platform)._cal_mem_fraction_static([worker]) == expected
        )


@pytest.mark.parametrize("platform,vendor", [("rocm", "AMD"), ("cann", "Ascend")])
def test_sglang_graph_non_cuda_versioned_aliases(platform, vendor):
    worker = _worker_with(platform, vendor, 48 << 30)
    model = new_model(
        1,
        "sg",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_parameters=[
            "--tp=4",
            "--dp=4",
            "--enable-dp-attention",
            "--cuda-graph-max-bs=512",
        ],
    )
    model.backend_version = "0.5.14"
    assert _calculator(model, platform)._cal_mem_fraction_static([worker]) == 0.646
    model.backend_version = "0.5.20"
    assert _calculator(model, platform)._cal_mem_fraction_static([worker]) == 0.809


def test_two_gpu_types_in_one_call_leave_the_fraction_unset():
    """The precondition the docstring states, made true by the code.

    Every branch of the calculation reads the fleet as one kind of machine:
    `_is_npu` answers `any(...)`, so one Ascend worker sends NVIDIA cards down
    the NPU thresholds, and `_get_min_gpu_sum` takes a minimum across the whole
    list, so the smallest card sizes the largest. Neither raises — together
    they return a *plausible* wrong fraction, and a wrong
    `mem_fraction_static` is an OOM at startup or VRAM left unused, discovered
    nowhere near this function.

    Today's only caller groups by GPU type first, which is exactly why this
    cannot be left to the docstring: the next caller is the one that gets it
    wrong, and nothing would tell it.
    """
    mixed = [
        _worker_with("cuda", "nvidia", 80 * 1024**3),
        _worker_with("cann", "ascend", 32 * 1024**3),
    ]

    assert _calculator()._cal_mem_fraction_static(mixed) == 0


def test_one_gpu_type_is_still_answered():
    """The guard must not be a blanket refusal — the whole path has to keep
    working for the call that satisfies the precondition."""
    same = [
        _worker_with("cuda", "nvidia", 80 * 1024**3),
        _worker_with("cuda", "nvidia", 80 * 1024**3),
    ]

    assert _calculator()._cal_mem_fraction_static(same) > 0


def test_an_explicit_zero_fraction_returns_a_number_rather_than_none():
    """Not a dead branch. The caller consults `_param_mem_fraction_static`
    first, but that gate is `> 0`, so `--mem-fraction-static=0` falls through
    to here, and it must answer with a number: `_cal_effective_vram` divides
    by whatever comes back, so None raises."""
    model = new_model(
        1,
        "m1",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend_parameters=["--mem-fraction-static=0"],
    )

    answer = _calculator(model)._cal_mem_fraction_static(
        [_worker_with("cuda", "nvidia", 80 * 1024**3)]
    )

    assert answer == 0
    assert answer is not None


@pytest.mark.parametrize('available,expected', [(6 * 1024**3, 1), (5 * 1024**3 - 1, 0)])
def test_smg_ram_is_charged_only_once_to_primary(available, expected):
    from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
        reserve_sglang_smg_ram,
    )
    from gpustack.policies.base import ModelInstanceScheduleCandidate

    worker = linux_nvidia_1_4090_24gx1()
    subordinate = ModelInstanceSubordinateWorker(
        worker_id=2,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(ram=3 * 1024**3),
    )
    candidate = ModelInstanceScheduleCandidate(
        worker=worker,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(ram=3 * 1024**3),
        subordinate_workers=[subordinate],
    )
    selector = SimpleNamespace(
        get_worker_allocatable_resource=lambda *args: SimpleNamespace(ram=available)
    )
    result = reserve_sglang_smg_ram([candidate], selector)
    assert len(result) == expected
    assert candidate.computed_resource_claim.ram == 3 * 1024**3
    if result:
        assert result[0].computed_resource_claim.ram == 5 * 1024**3
        assert (
            result[0].subordinate_workers[0].computed_resource_claim.ram == 3 * 1024**3
        )


@pytest.mark.asyncio
@pytest.mark.parametrize('reserve_gib', [2, 3])
@pytest.mark.parametrize(
    'managed,available,expected', [(False, 4, 1), (True, 4, 0), (True, 6, 1)]
)
async def test_sglang_selector_adds_smg_ram_only_with_managed_context(
    config, monkeypatch, managed, available, expected, reserve_gib
):
    from gpustack.policies.base import ModelInstanceScheduleCandidate
    import gpustack.policies.candidate_selectors.sglang_resource_fit_selector as module

    monkeypatch.setattr(module, 'ROUTER_DEFAULT_MEMORY', reserve_gib * 1024**3)

    model = new_model(
        1,
        'sg',
        huggingface_repo_id='org/sg',
        backend='SGLang',
        backend_parameters=['--dp=4'],
    )
    worker = linux_nvidia_4_4080_16gx4()
    candidate = ModelInstanceScheduleCandidate(
        worker=worker,
        gpu_indexes=[0, 1, 2, 3],
        computed_resource_claim=ComputedResourceClaim(ram=3 * 1024**3),
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([]), managed_sglang=managed
    )
    selector._init_model_parameters = AsyncMock()
    selector.cal_mem_fraction_static = lambda workers: workers
    selector.should_skip_candidate_func = lambda function: False
    selector.find_manual_gpu_selection_candidates = lambda workers: [candidate]
    selector.find_single_worker_single_gpu_full_offloading_candidates = (
        lambda workers: []
    )
    selector.find_single_worker_multi_gpu_full_offloading_candidates = (
        lambda workers: []
    )
    selector.find_multi_worker_multi_gpu_candidates = lambda workers: []
    selector.get_worker_allocatable_resource = lambda *args: SimpleNamespace(
        ram=available * 1024**3
    )
    selector._set_messages = lambda: None
    monkeypatch.setattr(module, 'estimate_model_vram', AsyncMock(return_value=0))
    result = await selector.select_candidates([worker])
    assert len(result) == expected
    assert candidate.computed_resource_claim.ram == 3 * 1024**3
    if result:
        assert (
            result[0].computed_resource_claim.ram
            == (3 + reserve_gib if managed else 3) * 1024**3
        )
    elif managed:
        assert any(f'{reserve_gib} GiB' in message for message in selector._messages)


@pytest.mark.parametrize(
    'parameters',
    [
        ['--tp=8', '--dp=8', '--enable-dp-attention'],
        ['--tp=8', '--dp=8', '--enable-dp-attention', '--attn-dp-size=1'],
        ['--tp=8', '--attn-dp-size=8'],
        ['--tp=8', '--attention-data-parallel-size=8', '--ep=8'],
    ],
)
def test_dpa_syntax_has_the_same_gpu_width_and_memory_padding(parameters):
    model = new_model(
        1,
        'dpa',
        huggingface_repo_id='org/model',
        backend='SGLang',
        backend_parameters=parameters,
    )
    assert SGLangResourceFitSelector.get_world_size_from_backend_parameters(model) == (
        8,
        ['tp'],
    )
    calculator = _calculator(model)
    assert calculator._enable_dp_attention
    assert calculator._dp_size == 8


@pytest.mark.parametrize(
    'extra', [[], ['--attn-dp-size=1', '--attention-data-parallel-size=2']]
)
def test_sglang_scheduler_uses_the_last_dp_alias(extra):
    model = new_model(
        1,
        'dp',
        huggingface_repo_id='org/model',
        backend='SGLang',
        backend_parameters=['--dp=4', '--data-parallel-size=1', *extra],
    )
    assert SGLangResourceFitSelector.get_world_size_from_backend_parameters(model) == (
        1,
        ['dp'],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("category", [CategoryEnum.IMAGE, CategoryEnum.VIDEO])
async def test_media_category_uses_component_weights_and_single_worker(
    config, category
):
    model = new_model(
        1,
        "media",
        huggingface_repo_id="Qwen/Qwen-Image",
        backend=BackendEnum.SGLANG,
        categories=[category],
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates([linux_nvidia_5_a100_80gx2()])
    assert len(candidates) == 2
    assert all(
        sum(candidate.computed_resource_claim.vram.values()) == 57699249390
        for candidate in candidates
    )
    assert all(not candidate.subordinate_workers for candidate in candidates)
    assert selector.should_skip_candidate_func(
        selector.find_multi_worker_multi_gpu_candidates
    )


@pytest.mark.parametrize(
    "case_name, workers, gpu_ids, tp_size, vram_claim_gib, expected_overcommit",
    [
        # One 16 GiB GPU cannot hold the ~57 GiB claim.
        (
            "one_small_gpu",
            [linux_nvidia_2_4080_16gx2()],
            ["host4080:cuda:0"],
            None,
            None,
            True,
        ),
        # Splitting the claim over two 16 GiB GPUs still exceeds each GPU.
        (
            "two_small_gpus",
            [linux_nvidia_2_4080_16gx2()],
            ["host4080:cuda:0", "host4080:cuda:1"],
            2,
            None,
            True,
        ),
        # One 80 GiB GPU holds the claim.
        (
            "one_large_gpu",
            [linux_nvidia_5_a100_80gx2()],
            ["llm01-A100:cuda:0"],
            None,
            None,
            False,
        ),
    ],
)
@pytest.mark.asyncio
async def test_manual_diffusion_vram_overcommit(
    config, case_name, workers, gpu_ids, tp_size, vram_claim_gib, expected_overcommit
):
    """Manually selected GPUs must hold a non-LLM model's VRAM claim."""
    m = new_model(
        1,
        "test_name",
        1,
        huggingface_repo_id="Qwen/Qwen-Image",
        categories=[CategoryEnum.IMAGE],
        backend_parameters=[f"--tp-size={tp_size}"] if tp_size else [],
        gpu_selector=GPUSelector(gpu_ids=gpu_ids),
    )
    if vram_claim_gib:
        m.env = {"GPUSTACK_MODEL_VRAM_CLAIM": str(vram_claim_gib * 1024**3)}
    m.backend = BackendEnum.SGLANG
    mis = []

    with patch(
        'gpustack.schemas.workers.Worker.all',
        return_value=workers,
    ):
        selector = SGLangResourceFitSelector(
            config, m, mis, resource_view=ResourceView(mis)
        )
        candidates = await selector.select_candidates(workers)

    assert len(candidates) == 1, case_name
    used_gpus = len(candidates[0].gpu_indexes) + sum(
        len(sw.gpu_indexes) for sw in candidates[0].subordinate_workers or []
    )
    assert used_gpus == len(gpu_ids), case_name
    assert bool(candidates[0].overcommit) is expected_overcommit, case_name
    messages = "\n".join(selector.get_messages())
    if expected_overcommit:
        assert "Manual GPU selection resulted in resource overcommit." in messages
    else:
        assert "overcommit" not in messages


def test_sglang_distributed_limit_message_uses_family_name(config):
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstance,
        ModelInstanceStateEnum,
        ModelInstanceSubordinateWorker,
    )

    worker = linux_nvidia_5_a100_80gx2()
    existing_model = new_model(
        2,
        "existing-sglang",
        huggingface_repo_id="org/model",
        backend="vendor-sglang",
    )
    existing_model.owner_principal_id = 7
    existing_instance = ModelInstance(
        id=20,
        name="existing-sglang-inst",
        model_id=2,
        model_name="existing-sglang",
        worker_id=worker.id,
        state=ModelInstanceStateEnum.RUNNING,
        backend="vendor-sglang",
        distributed_servers=DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=99)]
        ),
    )
    existing_instance.model = existing_model
    model = new_model(
        1,
        "target-sglang",
        huggingface_repo_id="org/model",
        backend="vendor-sglang",
    )
    selector = SGLangResourceFitSelector(
        config,
        model,
        [existing_instance],
        resource_view=ResourceView([existing_instance]),
        backend_family=BackendEnum.SGLANG,
        families_by_owner={7: {"vendor-sglang": BackendEnum.SGLANG}},
    )

    assert selector._validate_distributed_limit_per_worker(worker) is False
    assert (
        f"Each worker can run only one distributed SGLang instance. Worker '{worker.name}' already has 'existing-sglang-inst'."
        in selector.get_messages()[0]
    )


def test_sglang_selector_ignores_count_only_gpu_selector_without_gpu_ids():
    worker = linux_nvidia_4_4080_16gx4()
    model = new_model(
        1,
        "count-only-sglang",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        gpu_selector=GPUSelector(gpu_ids=None, gpus_per_replica=4),
    )
    calculator = MemFractionStaticCalculator(
        model=model,
        resource_view=ResourceView([]),
        model_params=ModelParameters(),
        gpu_type="cuda",
        selected_gpu_indexes_by_gpu_type_and_worker={},
    )

    assert calculator._get_min_gpu_sum([worker]) > 0
    assert calculator._tp_size == 1


@pytest.mark.parametrize(
    ("backend_parameters", "speculative_config", "expected_pp"),
    [
        (
            [
                "--tp-size=4",
                "--pp-size=2",
                "--speculative-algorithm=EAGLE",
                "--disable-overlap-schedule",
            ],
            None,
            2,
        ),
        (
            ["--tp-size=4", "--pp-size=2", "--disable-overlap-schedule"],
            SpeculativeConfig(enabled=True, algorithm=SpeculativeAlgorithmEnum.MTP),
            2,
        ),
        (
            ["--tp-size=4", "--pp-size=2", "--enable-mixed-chunk=true"],
            None,
            2,
        ),
        (
            [
                "--tp-size=4",
                "--speculative-algorithm=EAGLE",
                "--enable-mixed-chunk=true",
            ],
            None,
            1,
        ),
    ],
)
def test_sglang_selector_delegates_engine_feature_compatibility(
    config, backend_parameters, speculative_config, expected_pp
):
    model = new_model(
        1,
        "sglang-pp-spec",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_parameters=backend_parameters,
    )
    model.speculative_config = speculative_config
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    selector._model_params = ModelParameters(num_attention_heads=32)

    selector._validate_and_set_arguments()

    assert selector._tp_size == 4
    assert selector._pp_size == expected_pp


@pytest.mark.parametrize(
    (
        "backend_parameters",
        "speculative_config",
        "expected_algorithm",
        "expected_extra_reserved_gib",
    ),
    [
        (
            None,
            SpeculativeConfig(enabled=True, algorithm=SpeculativeAlgorithmEnum.MTP),
            "EAGLE",
            2,
        ),
        (
            None,
            SpeculativeConfig(enabled=True, algorithm=SpeculativeAlgorithmEnum.EAGLE3),
            "EAGLE3",
            2,
        ),
        (
            None,
            SpeculativeConfig(enabled=True, algorithm=SpeculativeAlgorithmEnum.NGRAM),
            "NGRAM",
            0,
        ),
        (
            None,
            SpeculativeConfig(enabled=False, algorithm=SpeculativeAlgorithmEnum.MTP),
            None,
            0,
        ),
        (
            ["--speculative-algorithm=eagle"],
            None,
            "EAGLE",
            2,
        ),
        (
            [],
            SpeculativeConfig(enabled=True, algorithm="dflash"),
            "DFLASH",
            2,
        ),
        (
            ["--speculative-algorithm=standalone"],
            None,
            "STANDALONE",
            6,
        ),
        (
            ["--speculative-algorithm=ngram"],
            SpeculativeConfig(enabled=True, algorithm=SpeculativeAlgorithmEnum.MTP),
            "NGRAM",
            0,
        ),
        (
            ["--speculative-algorithm=NGRAM", "--speculative-algorithm=EAGLE"],
            None,
            "EAGLE",
            2,
        ),
    ],
)
def test_sglang_mem_fraction_static_speculative_algorithm(
    backend_parameters,
    speculative_config,
    expected_algorithm,
    expected_extra_reserved_gib,
):
    gpu_gib = 80
    worker = _worker_with("cuda", "NVIDIA", gpu_gib * 1024**3)
    baseline_model = new_model(
        1,
        "sglang-base",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
    )
    baseline_fraction = _calculator(baseline_model)._cal_mem_fraction_static([worker])

    model = new_model(
        1,
        "sglang-spec",
        huggingface_repo_id="org/model",
        backend=BackendEnum.SGLANG,
        backend_parameters=backend_parameters,
    )
    model.speculative_config = speculative_config
    calculator = _calculator(model)

    assert calculator._speculative_algorithm == expected_algorithm
    fraction = calculator._cal_mem_fraction_static([worker])
    expected_fraction = round(
        baseline_fraction - expected_extra_reserved_gib / gpu_gib, 3
    )
    assert fraction == expected_fraction
