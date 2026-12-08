from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.scheduler import evaluator
from gpustack.schemas.model_evaluations import ModelEvaluationResult, RoleResourceClaim
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    CategoryEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    RoleSpec,
    SourceEnum,
)

GIB = 1024**3


def _fake_config(max_pos=262144, layers=48, kv_heads=4, attn_heads=32, head_dim=128):
    return SimpleNamespace(
        num_hidden_layers=layers,
        num_attention_heads=attn_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=max_pos,
        torch_dtype="bfloat16",
    )


def _candidate(
    vram_gib: float,
    weight_gib: float,
    num_gpus: int = 1,
    pretrained_config=None,
):
    vram_claim = int(weight_gib * GIB * 1.2) + 2 * GIB
    return ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1", cluster_id=1),
        gpu_indexes=list(range(num_gpus)),
        computed_resource_claim=ComputedResourceClaim(
            vram={i: int(vram_gib * GIB * 0.9) for i in range(num_gpus)},
            ram=4 * GIB,
        ),
        estimated_vram_claim=vram_claim,
        pretrained_config=pretrained_config or _fake_config(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,expected_flag",
    [
        (BackendEnum.VLLM, "--max-model-len=131072"),
        (BackendEnum.SGLANG, "--context-length=131072"),
    ],
)
async def test_apply_context_length_evaluation_populates_default_spec(
    backend, expected_flag
):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen3-30b-a3b-fp8",
        backend=backend,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=_candidate(vram_gib=80, weight_gib=31),
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == [expected_flag]


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_respects_user_cleared_empty_list():
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen3-30b-a3b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=[],
    )
    result = ModelEvaluationResult()

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=_candidate(vram_gib=80, weight_gib=31),
        candidates_by_role=None,
        user_supplied_backend_parameters=True,
        backend_families={},
    )

    assert result.default_spec is None


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_preserves_catalog_explicit_length():
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen3-30b-a3b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=["--max-model-len=65536"],
    )
    result = ModelEvaluationResult(default_spec=model.model_copy(deep=True))

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=_candidate(vram_gib=80, weight_gib=31),
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    assert result.default_spec.backend_parameters == ["--max-model-len=65536"]


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_preserves_explicit_user_length():
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=["--max-model-len=131072"],
    )
    result = ModelEvaluationResult()
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=_candidate(vram_gib=24, weight_gib=16, pretrained_config=cfg),
        candidates_by_role=None,
        user_supplied_backend_parameters=True,
        backend_families={},
    )

    assert result.default_spec is None
    assert result.scheduling_messages == []


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_pd_takes_tighter_role_limit():
    # Prefill on 80G fits 128K, Decode on 24G fits only 32K -> PD gets 32K.
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
    )
    result = ModelEvaluationResult(
        role_resource_claims=[
            RoleResourceClaim(role="prefill", replicas=1, ram=0, vram=0),
            RoleResourceClaim(role="decode", replicas=1, ram=0, vram=0),
        ]
    )
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=None,
        candidates_by_role={
            "prefill": [_candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)],
            "decode": [_candidate(vram_gib=24, weight_gib=8.5, pretrained_config=cfg)],
        },
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=32768"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefill_params,decode_params",
    [
        (["--tp=2"], None),
        ([], []),
    ],
)
async def test_apply_context_length_evaluation_skips_when_pd_role_sets_params(
    prefill_params, decode_params
):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill", replicas=1, backend_parameters=prefill_params),
            RoleSpec(name="decode", replicas=1, backend_parameters=decode_params),
            RoleSpec(name="router", replicas=1),
        ],
    )
    assert evaluator._has_user_supplied_backend_parameters(model) is True

    result = ModelEvaluationResult()
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=None,
        candidates_by_role={
            "prefill": [_candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)],
            "decode": [_candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)],
        },
        user_supplied_backend_parameters=evaluator._has_user_supplied_backend_parameters(
            model
        ),
        backend_families={},
    )

    assert result.default_spec is None


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_vgpu_loads_pretrained_config_lazily(
    monkeypatch,
):
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)

    async def _fake_loader(model, workers=None, backend_family=None):
        return cfg

    monkeypatch.setattr(evaluator, "get_pretrained_config_with_workers", _fake_loader)

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
    )
    # vGPU candidate carries raw slice VRAM + estimated_vram_claim, no pretrained_config.
    vgpu_cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1", cluster_id=1),
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(vram={0: 24 * GIB}, ram=4 * GIB),
        estimated_vram_claim=int(8.5 * GIB * 1.2) + 2 * GIB,
        pretrained_config=None,
    )
    result = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=vgpu_cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        workers=[SimpleNamespace(id=1, name="w1", cluster_id=1)],
    )

    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=32768"]


@pytest.mark.asyncio
async def test_evaluate_model_with_cache_contextvar_handoff_and_reset(monkeypatch):
    cfg = _fake_config(max_pos=262144, layers=48, kv_heads=4, attn_heads=32)
    cand = _candidate(vram_gib=80, weight_gib=31, pretrained_config=cfg)
    worker = SimpleNamespace(
        id=1,
        name="w1",
        cluster_id=1,
        model_dump=lambda **kwargs: {"id": 1, "name": "w1", "cluster_id": 1},
    )

    async def _fake_set_default_spec(session, prepared, workers, backend_families=None):
        if prepared.backend_parameters is None:
            prepared.backend_parameters = ["--enable-prefix-caching"]
            return True
        return False

    async def _fake_evaluate_model(
        config,
        session,
        prepared,
        workers,
        model_instances,
        *,
        defaults_applied=None,
        backend_families=None,
        **kwargs,
    ):
        user_supplied = evaluator._EVAL_USER_SUPPLIED_BACKEND_PARAMS.get()
        assert user_supplied is not None
        res = ModelEvaluationResult(
            compatible=True,
            default_spec=prepared.model_copy(deep=True) if defaults_applied else None,
        )
        await evaluator._apply_context_length_evaluation(
            model=prepared,
            result=res,
            candidate=cand,
            candidates_by_role=None,
            user_supplied_backend_parameters=user_supplied,
            backend_families=backend_families,
        )
        return res

    monkeypatch.setattr(evaluator, "set_default_spec", _fake_set_default_spec)
    monkeypatch.setattr(evaluator, "evaluate_model", _fake_evaluate_model)
    monkeypatch.setattr(evaluator, "cache_instances_in", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        evaluator.scheduler,
        "scheduling_backend_context",
        AsyncMock(return_value=({}, {})),
    )
    evaluator.evaluate_cache.clear()

    # 1. Input backend_parameters=None -> set_default_spec adds catalog flag,
    #    ContextVar stays False, so context length is appended to default_spec.
    model_omitted = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen3-30b-a3b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
    )
    res_omitted = await evaluator.evaluate_model_with_cache(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model_omitted,
        workers=[worker],
        model_instances=[],
    )
    assert res_omitted.default_spec is not None
    assert res_omitted.default_spec.backend_parameters == [
        "--enable-prefix-caching",
        "--max-model-len=131072",
    ]
    assert evaluator._EVAL_USER_SUPPLIED_BACKEND_PARAMS.get() is None

    # 2. Input backend_parameters=[] -> ContextVar is True, no injection occurs.
    model_cleared = model_omitted.model_copy(update={"backend_parameters": []})
    res_cleared = await evaluator.evaluate_model_with_cache(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model_cleared,
        workers=[worker],
        model_instances=[],
    )
    assert res_cleared.default_spec is None
    assert evaluator._EVAL_USER_SUPPLIED_BACKEND_PARAMS.get() is None


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_pd_skips_zero_replica_role():
    # A 0-replica role produces no candidate and must not clamp active roles to 8K.
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen3-30b-a3b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(name="prefill", replicas=1),
            RoleSpec.model_construct(name="decode", replicas=0),
            RoleSpec(name="router", replicas=1),
        ],
    )
    result = ModelEvaluationResult()
    cfg = _fake_config(max_pos=262144, layers=48, kv_heads=4, attn_heads=32)
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=None,
        candidates_by_role={
            "prefill": [_candidate(vram_gib=80, weight_gib=31, pretrained_config=cfg)],
        },
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=131072"]


@pytest.mark.asyncio
async def test_evaluate_model_multi_replica_sizes_for_tightest_replica_placement(
    monkeypatch,
):
    # Multi-replica evaluation simulates placing every requested replica and
    # uses the lowest safe context length across all placements.
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand_80g = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    cand_80g.worker = SimpleNamespace(id=1, name="w-80g", cluster_id=1)
    cand_24g = _candidate(vram_gib=24, weight_gib=8.5, pretrained_config=cfg)
    cand_24g.worker = SimpleNamespace(id=2, name="w-24g", cluster_id=1)

    worker_80g = SimpleNamespace(id=1, name="w-80g", cluster_id=1)
    worker_24g = SimpleNamespace(id=2, name="w-24g", cluster_id=1)

    async def _fake_find_candidate(
        session,
        config,
        model,
        workers,
        model_instances,
        **kwargs,
    ):
        occupied_workers = {mi.worker_id for mi in model_instances}
        if 1 not in occupied_workers:
            return cand_80g, []
        if 2 not in occupied_workers:
            return cand_24g, []
        return None, []

    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    monkeypatch.setattr(evaluator, "set_gguf_model_file_path", AsyncMock())
    monkeypatch.setattr(
        evaluator, "evaluate_model_input", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(
        evaluator, "evaluate_model_metadata", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(
        evaluator, "evaluate_environment", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(
        evaluator,
        "evaluate_hybrid_model_kv_cache",
        AsyncMock(return_value=(True, [])),
    )
    monkeypatch.setattr(
        evaluator.scheduler,
        "scheduling_backend_context",
        AsyncMock(return_value=({}, {})),
    )
    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find_candidate)

    # Single replica fits on the 80 GiB worker -> recommends 128K.
    model_1 = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=1,
        backend_parameters=None,
    )
    res_1 = await evaluator.evaluate_model(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model_1,
        workers=[worker_80g, worker_24g],
        model_instances=[],
    )
    assert res_1.default_spec is not None
    assert res_1.default_spec.backend_parameters == ["--max-model-len=131072"]

    # Two replicas place the second replica onto the 24 GiB worker -> clamped to 32K.
    model_2 = model_1.model_copy(update={"replicas": 2})
    res_2 = await evaluator.evaluate_model(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model_2,
        workers=[worker_80g, worker_24g],
        model_instances=[],
    )
    assert res_2.default_spec is not None
    assert res_2.default_spec.backend_parameters == ["--max-model-len=32768"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,run_command",
    [
        (BackendEnum.VLLM, "vllm serve {{model_path}} --max-model-len=8192"),
        (BackendEnum.VLLM, "vllm serve {{model_path}} --max-model-len 8192"),
        (BackendEnum.SGLANG, "python -m sglang.launch_server --context-length=8192"),
    ],
)
async def test_apply_context_length_evaluation_honors_explicit_run_command(
    backend, run_command
):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen3-30b-a3b-fp8",
        backend=backend,
        categories=[CategoryEnum.LLM],
        run_command=run_command,
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=_candidate(vram_gib=80, weight_gib=31),
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    assert result.default_spec is None


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_honors_backend_version_run_command(
    monkeypatch,
):
    version_cfg = SimpleNamespace(
        built_in_frameworks=None,
        run_command="vllm serve {{model_path}} --max-model-len=8192",
    )
    definition = SimpleNamespace(
        backend_source="custom",
        default_run_command=None,
        version_configs=SimpleNamespace(root={"v1": version_cfg}),
        get_version_config=lambda v: (version_cfg, v),
    )
    monkeypatch.setattr(
        evaluator,
        "load_backend_definition",
        AsyncMock(return_value=definition),
    )

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen3-30b-a3b-fp8",
        backend="custom-vllm",
        backend_version="v1",
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=_candidate(vram_gib=80, weight_gib=31),
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={"custom-vllm": BackendEnum.VLLM},
        session=SimpleNamespace(),
    )

    assert result.default_spec is None


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_respects_non_context_run_command_flags():
    # A run_command without a context flag still receives a recommendation and
    # its KV cache dtype flag informs the sizing estimate.
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        run_command="vllm serve {{model_path}} --kv-cache-dtype fp8",
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=_candidate(vram_gib=24, weight_gib=8.5, pretrained_config=cfg),
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    # Without fp8 KV cache, 24G fits 32K; with fp8 KV cache from run_command, it fits 64K.
    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=65536"]


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_pd_honors_role_run_command():
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                run_command="vllm serve {{model_path}} --max-model-len=8192",
            ),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
    )
    result = ModelEvaluationResult()
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=None,
        candidates_by_role={
            "prefill": [_candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)],
            "decode": [_candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)],
        },
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    assert result.default_spec is None


@pytest.mark.asyncio
async def test_simulate_replica_candidates_skips_homogeneous_and_stops_at_min_tier(
    monkeypatch,
):
    def _worker(worker_id: int, vram_gib: int):
        return SimpleNamespace(
            id=worker_id,
            name=f"w{worker_id}",
            cluster_id=1,
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(
                        index=0, memory=SimpleNamespace(total=vram_gib * GIB)
                    )
                ]
            ),
        )

    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=8,
        backend_parameters=None,
    )

    # 1. Homogeneous cluster (all 80 GiB): zero extra find_candidate calls.
    w1, w2 = _worker(1, 80), _worker(2, 80)
    first_80g = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    first_80g.worker = w1
    calls = 0

    async def _fail_if_called(*args, **kwargs):
        nonlocal calls
        calls += 1
        return None, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fail_if_called)
    homogeneous = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=first_80g,
        cluster_workers=[w1, w2],
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert homogeneous == [first_80g]
    assert calls == 0

    # 2. Heterogeneous cluster (80 GiB + 24 GiB + 24 GiB): stops after hitting 24 GiB.
    w_small = _worker(3, 24)
    cand_24g = _candidate(vram_gib=24, weight_gib=8.5, pretrained_config=cfg)
    cand_24g.worker = w_small

    async def _return_small(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cand_24g, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _return_small)
    heterogeneous = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=first_80g,
        cluster_workers=[w1, w2, w_small],
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert heterogeneous == [first_80g, cand_24g]
    assert calls == 1


@pytest.mark.asyncio
async def test_simulate_replica_candidates_preserves_spread_with_real_placement_scorer(
    monkeypatch,
):
    # Unsaved ModelSpec has no id; _simulate_replica_candidates assigns a synthetic
    # id so PlacementScorer.score_spread spreads Replica 2 onto Worker 2 (24 GiB)
    # instead of tying and leaving both replicas on Worker 1 (2x80 GiB).
    from gpustack.policies.resource_view import ResourceView
    from gpustack.policies.scorers.placement_scorer import PlacementScorer
    from gpustack.scheduler.scheduler import pick_highest_score_candidate

    def _worker(worker_id: int, gpu_totals_gib: list[int]):
        return SimpleNamespace(
            id=worker_id,
            name=f"w{worker_id}",
            cluster_id=1,
            status=SimpleNamespace(
                memory=SimpleNamespace(total=256 * GIB),
                gpu_devices=[
                    SimpleNamespace(
                        index=idx,
                        memory=SimpleNamespace(total=gib * GIB),
                    )
                    for idx, gib in enumerate(gpu_totals_gib)
                ],
            ),
        )

    w1 = _worker(1, [80, 80])
    w2 = _worker(2, [24])
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    weight_gib = 8.5
    vram_claim = int(weight_gib * GIB * 1.2) + 2 * GIB

    def _cand(worker, gpu_idx: int, vram_gib: int):
        return ModelInstanceScheduleCandidate(
            worker=worker,
            gpu_indexes=[gpu_idx],
            computed_resource_claim=ComputedResourceClaim(
                vram={gpu_idx: int(vram_gib * GIB * 0.9)},
                ram=4 * GIB,
            ),
            estimated_vram_claim=vram_claim,
            pretrained_config=cfg,
        )

    first_cand = _cand(w1, 0, 80)

    async def _real_spread_find_candidate(
        session,
        config,
        model,
        workers,
        model_instances,
        resource_view=None,
        **kwargs,
    ):
        assert getattr(model, "id", None) is not None
        occupied = {
            (mi.worker_id, g) for mi in model_instances for g in (mi.gpu_indexes or [])
        }
        pool = []
        for worker, gpu_idx, gib in ((w1, 0, 80), (w1, 1, 80), (w2, 0, 24)):
            if (worker.id, gpu_idx) not in occupied:
                pool.append(_cand(worker, gpu_idx, gib))
        view = resource_view or ResourceView(model_instances)
        scored = await PlacementScorer(
            model, model_instances, resource_view=view
        ).score(pool)
        return pick_highest_score_candidate(scored), []

    monkeypatch.setattr(
        evaluator.scheduler, "find_candidate", _real_spread_find_candidate
    )

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=2,
        backend_parameters=None,
    )
    assert not hasattr(model, "id")

    candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=first_cand,
        cluster_workers=[w1, w2],
        cluster_model_instances=[],
        resource_view=ResourceView([]),
        backend_families={},
        families_by_owner={},
    )
    assert not hasattr(model, "id")
    assert len(candidates) == 2
    assert candidates[1].worker.id == 2

    result = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=first_cand,
        candidates=candidates,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )
    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=32768"]


@pytest.mark.asyncio
async def test_simulate_replica_candidates_short_circuits_vgpu(monkeypatch):
    vgpu_cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1", cluster_id=1),
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(
            vram={0: 24 * GIB},
            ram=4 * GIB,
        ),
        estimated_vram_claim=int(8.5 * GIB * 1.2) + 2 * GIB,
    )
    calls = 0

    async def _fail_if_called(*args, **kwargs):
        nonlocal calls
        calls += 1
        return None, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fail_if_called)

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=8,
        backend_parameters=None,
    )
    candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=vgpu_cand,
        cluster_workers=[SimpleNamespace(id=1, name="w1", cluster_id=1)],
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert candidates == [vgpu_cand]
    assert calls == 0


@pytest.mark.asyncio
async def test_evaluate_model_skips_replica_simulation_when_run_command_sets_limit(
    monkeypatch,
):
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    worker = SimpleNamespace(id=1, name="w1", cluster_id=1)
    calls = 0

    async def _counting_find_candidate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cand, []

    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    monkeypatch.setattr(evaluator, "set_gguf_model_file_path", AsyncMock())
    monkeypatch.setattr(
        evaluator, "evaluate_model_input", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(
        evaluator, "evaluate_model_metadata", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(
        evaluator, "evaluate_environment", AsyncMock(return_value=(True, []))
    )
    monkeypatch.setattr(
        evaluator,
        "evaluate_hybrid_model_kv_cache",
        AsyncMock(return_value=(True, [])),
    )
    monkeypatch.setattr(
        evaluator.scheduler,
        "scheduling_backend_context",
        AsyncMock(return_value=({}, {})),
    )
    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _counting_find_candidate)

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=4,
        run_command="vllm serve {{model_path}} --max-model-len=8192",
        backend_parameters=None,
    )
    res = await evaluator.evaluate_model(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        workers=[worker],
        model_instances=[],
    )
    assert res.default_spec is None
    assert calls == 1


@pytest.mark.asyncio
async def test_simulate_replica_candidates_short_circuits_homogeneous_multi_gpu(
    monkeypatch,
):
    def _worker(worker_id: int):
        return SimpleNamespace(
            id=worker_id,
            name=f"w{worker_id}",
            cluster_id=1,
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(
                        index=i,
                        type="cuda",
                        memory=SimpleNamespace(total=80 * GIB),
                    )
                    for i in range(8)
                ]
            ),
        )

    w1, w2 = _worker(1), _worker(2)
    cfg = _fake_config(max_pos=131072, layers=48, kv_heads=8, head_dim=128)
    first_tp4 = _candidate(
        vram_gib=80, weight_gib=120, num_gpus=4, pretrained_config=cfg
    )
    first_tp4.worker = w1
    calls = 0

    async def _fail_if_called(*args, **kwargs):
        nonlocal calls
        calls += 1
        return None, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fail_if_called)

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/large-model",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=4,
        backend_parameters=None,
    )
    candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=first_tp4,
        cluster_workers=[w1, w2],
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert candidates == [first_tp4]
    assert calls == 0
