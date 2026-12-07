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
