from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpustack.policies.base import ModelInstanceScheduleCandidate
from gpustack.scheduler import evaluator
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.model_evaluations import ModelEvaluationResult, RoleResourceClaim
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.models import (
    BackendEnum,
    BackendSourceEnum,
    CategoryEnum,
    ComputedResourceClaim,
    DisaggregationSpec,
    RoleSpec,
    SourceEnum,
)
from gpustack.utils.inference_backend import versioned_run_command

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
@pytest.mark.parametrize("flag", ["--max-model-len=65536", "--max-model-len 65536"])
async def test_apply_context_length_evaluation_preserves_catalog_explicit_length(flag):
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen3-30b-a3b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        backend_parameters=[flag],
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

    assert result.default_spec.backend_parameters == [flag]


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
    assert res_2.placement_preview is None

    # Capacity checks must also run with explicit parameters, when there
    # is no context recommendation to compute.
    for replicas in (2, 3):
        model = model_1.model_copy(
            update={"replicas": replicas, "backend_parameters": ["--tp=1"]}
        )
        result = await evaluator.evaluate_model(
            config=SimpleNamespace(),
            session=SimpleNamespace(),
            model=model,
            workers=[worker_80g, worker_24g],
            model_instances=[],
            include_placement=True,
        )
        assert result.compatible is (replicas == 2)
        preview = result.placement_preview
        assert (preview.requested_replicas, preview.placeable_replicas) == (replicas, 2)
        assert [i.workers[0].worker_name for i in preview.instances] == [
            "w-80g",
            "w-24g",
        ]
        if replicas == 3:
            assert "2 of 3" in " ".join(result.scheduling_messages)

    # When all sampled placements fit, the budget is not proof of exhaustion.
    monkeypatch.setattr(evaluator, "_MAX_PLACEMENT_REPLICA_SIMULATIONS", 2)
    limited = await evaluator.evaluate_model(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        workers=[worker_80g, worker_24g],
        model_instances=[],
        include_placement=True,
    )
    assert limited.error
    assert "simulation limit" in limited.error_message
    assert limited.placement_preview is None
    assert not limited.scheduling_messages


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
@pytest.mark.parametrize("version", [None, "nightly"])
@pytest.mark.parametrize(
    "raw", ["{}", "null", None], ids=["empty", "json-null", "sql-null"]
)
async def test_missing_version_map_preserves_explicit_context_limit(
    monkeypatch, read_backend_version_configs, version, raw
):
    backend = InferenceBackend(
        backend_name="vendor",
        backend_family=BackendEnum.VLLM,
        default_entrypoint="vllm",
        default_run_command="serve {{model_path}} --max-model-len={{LIMIT}}",
        default_env={"LIMIT": "8192"},
    )
    backend.version_configs = read_backend_version_configs(raw)
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )
    model = ModelSpec(
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend="vendor",
        backend_version=version,
        categories=[CategoryEnum.LLM],
    )
    param, entries, explicit = await evaluator._collect_context_length_entries(
        model, None, None, {"vendor": BackendEnum.VLLM}, session=object()
    )
    assert param == "max-model-len"
    assert explicit
    assert entries[0][-1] == ["vllm", "serve", "/model", "--max-model-len=8192"]
    assert backend.version_configs.root == {}


@pytest.mark.parametrize(
    "version,expected",
    [("pinned", "serve --max-model-len=4096"), ("missing", "serve")],
)
def test_launch_config_fallback_uses_only_the_requested_version(version, expected):
    definition = SimpleNamespace(
        get_version_config=Mock(side_effect=KeyError(version)),
        version_configs=VersionConfigDict(
            root={"pinned": {"run_command": "serve --max-model-len=4096"}}
        ),
        default_run_command="serve",
        get_container_entrypoint=lambda version: ["vllm"],
    )
    entrypoint, command, _, _ = evaluator._extract_definition_launch_config(
        definition, "vendor", version, family_backend=True
    )
    assert entrypoint == ["vllm"]
    assert command == expected


@pytest.mark.parametrize(
    "source",
    [BackendSourceEnum.BUILT_IN, BackendSourceEnum.COMMUNITY, BackendSourceEnum.CUSTOM],
    ids=["built-in", "community", "family"],
)
@pytest.mark.parametrize("version", [None, "", "custom", "runner", "removed"])
@pytest.mark.parametrize("image_name", [None, "explicit:latest"])
def test_sglang_placement_and_worker_command_selection(source, version, image_name):
    family = source == BackendSourceEnum.CUSTOM
    definition = InferenceBackend(
        backend_name="vendor-sglang" if family else BackendEnum.SGLANG,
        backend_family=BackendEnum.SGLANG if family else None,
        backend_source=source,
        is_built_in=source == BackendSourceEnum.BUILT_IN,
        default_version="custom",
        default_run_command="--tp=4",
        version_configs=VersionConfigDict(
            root={
                "custom": {
                    "image_name": "vendor:custom",
                    "run_command": "--tp={{gpu_count}}",
                },
                "runner": {"built_in_frameworks": ["cuda"], "run_command": "--tp=2"},
            }
        ),
    )
    _, placement, _, resolved = evaluator._extract_definition_launch_config(
        definition, definition.backend_name, version, family, image_name
    )
    worker, _ = versioned_run_command(definition, version, family_backend=family)

    if version is None and image_name is None:
        # Placement anticipates the version the Worker records during image
        # resolution, before it builds the command.
        assert resolved == "custom"
        assert placement == "--tp={{gpu_count}}"
        assert worker == (placement if family else None)
        worker, _ = versioned_run_command(definition, resolved, family_backend=family)
    else:
        assert resolved is None
    assert placement == worker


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
@pytest.mark.parametrize(
    "backend,flags,gpus,expected",
    [
        (BackendEnum.VLLM, "--kv-cache-dtype fp8", 1, 65536),
        (BackendEnum.VLLM, '--response-role="user\'s assistant"', 1, 32768),
        (BackendEnum.VLLM, '--response-role="a --max-model-len=8192"', 1, 32768),
        (BackendEnum.VLLM, '--response-role="a --config demo"', 1, 32768),
        (BackendEnum.VLLM, '--response-role="a --kv-cache-dtype fp8"', 1, 32768),
        (BackendEnum.VLLM, '--response-role="a --kv-cache-memory-bytes=1G"', 1, 32768),
        (BackendEnum.VLLM, '--response-role="a --tp=1"', 2, 65536),
        (BackendEnum.SGLANG, '--served-model-name="a --context-length=8192"', 1, 32768),
        (BackendEnum.SGLANG, '--served-model-name="a --tp=1"', 2, 65536),
    ],
)
async def test_context_length_reads_only_standalone_flags(
    backend, flags, gpus, expected
):
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=backend,
        categories=[CategoryEnum.LLM],
        run_command="{{model_path}} " + flags,
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=_candidate(24, 8.5, num_gpus=gpus, pretrained_config=cfg),
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    assert result.default_spec is not None
    flag = "--max-model-len" if backend == BackendEnum.VLLM else "--context-length"
    assert result.default_spec.backend_parameters == [f"{flag}={expected}"]


@pytest.mark.asyncio
async def test_placed_launch_keeps_entrypoint_tokens_and_excludes_packed_params(
    monkeypatch,
):
    entrypoint = ["vllm", "serve", "--response-role=assistant --config demo"]
    definition = SimpleNamespace(
        get_version_config=lambda v: (None, v),
        get_container_entrypoint=lambda v: entrypoint,
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=definition)
    )
    model = ModelSpec(
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend=BackendEnum.VLLM,
        backend_version="0.33.0",
        run_command="{{model_path}}",
        backend_parameters=["--tp 2"],
    )
    extra = await evaluator._resolve_placed_launch_extra_args(
        SimpleNamespace(), model, None, _candidate(24, 8.5)
    )
    assert extra == [*entrypoint, "/model"]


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
async def test_simulate_replica_candidates_homogeneous_multi_gpu_catches_tighter_tp_pp(
    monkeypatch,
):
    # Even on identical 80 GiB GPUs, node fragmentation can place Replica 1 at
    # TP8/PP2 ([8, 8] -> 16 GPUs) and Replica 2 at TP4/PP3 ([4, 4, 4] -> 12 GPUs),
    # which has tighter per-GPU KV headroom and must tighten the shared context.
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    def _worker(worker_id: int):
        return SimpleNamespace(
            id=worker_id,
            name=f"h100-{worker_id}",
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

    workers = [_worker(i) for i in range(1, 6)]
    # Large model (~700 GiB weights, 80 layers, 32 kv heads, head_dim 128, bf16):
    # - Replica 1 [8, 8] (16 GPUs, TP8/PP2): weight/gpu=43.75G, avail_kv~24.1G -> 128K
    # - Replica 2 [4, 4, 4] (12 GPUs, TP4/PP3): weight/gpu=58.33G, avail_kv~8.75G -> 32K
    cfg = _fake_config(
        max_pos=131072, layers=80, kv_heads=32, attn_heads=64, head_dim=128
    )
    weight_bytes = 700 * GIB
    vram_claim = int(weight_bytes * 1.2) + 2 * GIB

    cand_tp8_pp2 = ModelInstanceScheduleCandidate(
        worker=workers[0],
        gpu_indexes=list(range(8)),
        computed_resource_claim=ComputedResourceClaim(
            vram={i: int(80 * GIB * 0.9) for i in range(8)},
            ram=16 * GIB,
        ),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_indexes=list(range(8)),
                computed_resource_claim=ComputedResourceClaim(
                    vram={i: int(80 * GIB * 0.9) for i in range(8)},
                    ram=16 * GIB,
                ),
            )
        ],
        estimated_vram_claim=vram_claim,
        pretrained_config=cfg,
    )
    cand_tp4_pp3 = ModelInstanceScheduleCandidate(
        worker=workers[2],
        gpu_indexes=list(range(4)),
        computed_resource_claim=ComputedResourceClaim(
            vram={i: int(80 * GIB * 0.9) for i in range(4)},
            ram=16 * GIB,
        ),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=4,
                gpu_indexes=list(range(4)),
                computed_resource_claim=ComputedResourceClaim(
                    vram={i: int(80 * GIB * 0.9) for i in range(4)},
                    ram=16 * GIB,
                ),
            ),
            ModelInstanceSubordinateWorker(
                worker_id=5,
                gpu_indexes=list(range(4)),
                computed_resource_claim=ComputedResourceClaim(
                    vram={i: int(80 * GIB * 0.9) for i in range(4)},
                    ram=16 * GIB,
                ),
            ),
        ],
        estimated_vram_claim=vram_claim,
        pretrained_config=cfg,
    )

    # Nodes 3-5 have 4 GPUs already occupied by existing workloads (fragmented),
    # so Replica 2 lands on [4, 4, 4] (12 GPUs, TP4/PP3).
    existing_instances = [
        SimpleNamespace(
            worker_id=wid,
            model_id=99,
            gpu_indexes=[4, 5, 6, 7],
            gpu_type="cuda",
            computed_resource_claim=ComputedResourceClaim(
                vram={i: int(80 * GIB * 0.9) for i in range(4, 8)},
                ram=4 * GIB,
            ),
            distributed_servers=None,
            role=None,
            deleted_at=None,
        )
        for wid in (3, 4, 5)
    ]

    seen_cached = {}

    async def _fake_find_candidate(*args, **kwargs):
        from gpustack.policies.utils import _CACHED_ESTIMATE_VRAM
        from gpustack.scheduler.calculator import _CACHED_PRETRAINED_CONFIG

        seen_cached["cfg"] = _CACHED_PRETRAINED_CONFIG.get()
        seen_cached["vram"] = _CACHED_ESTIMATE_VRAM.get()
        return cand_tp4_pp3, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find_candidate)

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/large-model",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=2,
        backend_parameters=None,
    )
    candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=cand_tp8_pp2,
        cluster_workers=workers,
        cluster_model_instances=existing_instances,
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert candidates == [cand_tp8_pp2, cand_tp4_pp3]
    assert seen_cached["cfg"] == (model.model_source_key, cfg)
    assert seen_cached["vram"] == (model.model_source_key, vram_claim)

    # When all 5 nodes are completely idle identical 8xH100s, full-node [8, 8]
    # placement converges immediately with zero extra find_candidate calls.
    idle_calls = 0

    async def _fail_on_idle(*args, **kwargs):
        nonlocal idle_calls
        idle_calls += 1
        return None, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fail_on_idle)
    idle_candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model.model_copy(update={"replicas": 20}),
        first_candidate=cand_tp8_pp2,
        cluster_workers=workers,
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert idle_candidates == [cand_tp8_pp2]
    assert idle_calls == 0

    res_single = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model.model_copy(update={"replicas": 1}),
        result=res_single,
        candidate=cand_tp8_pp2,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        workers=workers,
    )
    res_pair = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=res_pair,
        candidate=cand_tp8_pp2,
        candidates=candidates,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        workers=workers,
    )
    assert res_single.default_spec.backend_parameters == ["--max-model-len=131072"]
    assert res_pair.default_spec.backend_parameters == ["--max-model-len=32768"]


@pytest.mark.asyncio
async def test_simulate_replica_candidates_beyond_16_stops_at_floor(monkeypatch):
    # Catches a tighter placement at replica 18 and stops immediately once the
    # minimum context floor (1024) is reached rather than continuing to 25.
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand_80g = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    # 12.4 GiB usable VRAM with 8.5 GiB weights (~10.925 GiB non-KV) leaves
    # ~0.23 GiB KV -> fits 1024 (128 MiB) but not 2048 (256 MiB).
    cand_tight = _candidate(vram_gib=12.4, weight_gib=8.5, pretrained_config=cfg)
    calls = 0

    async def _fake_find_candidate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 17:
            return cand_tight, []
        return cand_80g, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find_candidate)

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=25,
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    async def _sim(is_at_floor=None):
        return await evaluator._simulate_replica_candidates(
            config=SimpleNamespace(),
            session=SimpleNamespace(),
            model=model,
            first_candidate=cand_80g,
            cluster_workers=[SimpleNamespace(id=1, name="w1", cluster_id=1)],
            cluster_model_instances=[],
            resource_view=None,
            backend_families={},
            families_by_owner={},
            is_at_floor=is_at_floor,
        )

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand_80g,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        simulate_replicas=_sim,
    )
    assert calls == 17
    assert result.default_spec.backend_parameters == ["--max-model-len=1024"]


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_renders_run_command_env_and_entrypoint(
    monkeypatch,
):
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)

    # 1. Templated env variable expanding to --max-model-len=8192 is honored.
    model_env_tpl = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        run_command="{{model_path}} {{EXTRA_ARGS}}",
        env={"EXTRA_ARGS": "--max-model-len=8192"},
        backend_parameters=None,
    )
    res_env_tpl = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model_env_tpl,
        result=res_env_tpl,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )
    assert res_env_tpl.default_spec is None

    # 2. Unresolved non-runtime placeholder conservatively skips recommendation.
    model_unresolved = model_env_tpl.model_copy(update={"env": None})
    res_unresolved = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model_unresolved,
        result=res_unresolved,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )
    assert res_unresolved.default_spec is None

    # 3. Limit declared in backend container entrypoint is honored.
    definition = SimpleNamespace(
        backend_source="custom",
        default_run_command=None,
        default_entrypoint=None,
        version_configs=None,
        get_version_config=lambda v: (None, v),
        get_container_entrypoint=lambda v: ["vllm", "serve", "--max-model-len=8192"],
        get_backend_env=lambda v: {},
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=definition)
    )
    model_entry = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend="custom-vllm",
        backend_version="v1",
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
    )
    res_entry = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model_entry,
        result=res_entry,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={"custom-vllm": BackendEnum.VLLM},
        session=SimpleNamespace(),
    )
    assert res_entry.default_spec is None

    # 4. Failing to load backend definition conservatively skips recommendation.
    monkeypatch.setattr(
        evaluator,
        "load_backend_definition",
        AsyncMock(side_effect=RuntimeError("db unavailable")),
    )
    res_err = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model_entry,
        result=res_err,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={"custom-vllm": BackendEnum.VLLM},
        session=SimpleNamespace(),
    )
    assert res_err.default_spec is None


@pytest.mark.asyncio
async def test_family_backend_default_version_env_merges_into_kv_sizing(monkeypatch):
    # Family backend omits backend_version -> resolved_version ("v1-default") is
    # passed to get_backend_env, and VLLM_MLA_DISABLE=1 from version env merges
    # into KV sizing so DeepSeek-V3 is sized as uncompressed MHA.
    import json
    from pathlib import Path
    from gpustack.utils.model_config import safe_pretrained_config_from_dict

    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "model_configs"
        / "deepseek_v3.json"
    )
    ds_cfg = safe_pretrained_config_from_dict(json.loads(fixture_path.read_text()))

    version_cfg = SimpleNamespace(
        built_in_frameworks=None,
        run_command="vllm serve {{model_path}} {{EXTRA_ARGS}}",
        entrypoint=None,
    )
    requested_env_versions = []

    def _get_backend_env(ver):
        requested_env_versions.append(ver)
        if ver == "v1-default":
            return {"VLLM_MLA_DISABLE": "1", "EXTRA_ARGS": "--trust-remote-code"}
        return {}

    definition = SimpleNamespace(
        backend_source="custom",
        default_run_command=None,
        default_entrypoint=None,
        version_configs=SimpleNamespace(root={"v1-default": version_cfg}),
        get_version_config=lambda v: (version_cfg, "v1-default"),
        get_container_entrypoint=lambda v: None,
        get_backend_env=_get_backend_env,
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=definition)
    )

    # 8x80G GPUs with ~420 GiB weights -> ~15 GiB KV/GPU:
    # compressed MLA fits 64K, uncompressed MHA (VLLM_MLA_DISABLE=1) steps down to 8K.
    cand = _candidate(vram_gib=80, weight_gib=420, num_gpus=8, pretrained_config=ds_cfg)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="deepseek-ai/DeepSeek-V3",
        backend="custom-vllm",
        backend_version=None,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
    )
    result = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={"custom-vllm": BackendEnum.VLLM},
        session=SimpleNamespace(),
    )
    assert requested_env_versions == ["v1-default"]
    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=8192"]


@pytest.mark.asyncio
async def test_run_command_gpu_count_renders_per_candidate():
    # run_command with --tensor-parallel-size {{gpu_count}} on a 4-GPU candidate
    # must render tp=4 (not hardcoded tp=1) so weights & KV shard across 4 GPUs.
    cfg = _fake_config(max_pos=131072, layers=48, kv_heads=8, head_dim=128)
    cand_4gpu = _candidate(
        vram_gib=40, weight_gib=60, num_gpus=4, pretrained_config=cfg
    )
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen-32b",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        run_command="vllm serve {{model_path}} --tensor-parallel-size {{gpu_count}}",
        backend_parameters=None,
    )
    result = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand_4gpu,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )
    # With tp=4: weight/gpu=15G, avail_kv~18.25G, 128K KV=6G (12G with 2x) -> 128K.
    # If gpu_count were hardcoded to 1, weight/gpu=60G > 36G -> would drop to 8K.
    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=131072"]


@pytest.mark.asyncio
async def test_pd_role_run_command_runtime_placeholders_stay_resolvable():
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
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
                run_command="vllm serve {{model_path}} --served-model-name {{role}}-{{group_id}} --host {{net_device}}",
            ),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
    )
    result = ModelEvaluationResult()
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
    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=131072"]


@pytest.mark.asyncio
async def test_idle_homogeneous_full_node_cluster_guards_partial_and_reservations(
    monkeypatch,
):
    from gpustack.policies.base import Allocated
    from gpustack.policies.resource_view import ResourceView

    def _mixed_worker(wid: int):
        return SimpleNamespace(
            id=wid,
            name=f"w{wid}",
            cluster_id=1,
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(
                        index=0, type="cuda", memory=SimpleNamespace(total=80 * GIB)
                    ),
                    SimpleNamespace(
                        index=1, type="cuda", memory=SimpleNamespace(total=40 * GIB)
                    ),
                ]
            ),
        )

    w1, w2 = _mixed_worker(1), _mixed_worker(2)
    # W1:GPU1 (40G) is already occupied; Replica 1 takes W1:GPU0 (80G).
    # Must NOT skip simulation for W2's 40G GPU.
    existing = SimpleNamespace(
        worker_id=1,
        model_id=99,
        gpu_indexes=[1],
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(
            vram={1: int(40 * GIB * 0.9)}, ram=4 * GIB
        ),
        distributed_servers=None,
        role=None,
        deleted_at=None,
    )
    cand_w1_g0 = ModelInstanceScheduleCandidate(
        worker=w1,
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(
            vram={0: int(80 * GIB * 0.9)}, ram=4 * GIB
        ),
    )
    assert (
        evaluator._is_idle_homogeneous_full_node_cluster(
            [w1, w2], [existing], cand_w1_g0
        )
        is False
    )

    # External cache reservation on W2 prevents idle full-node short-circuit.
    cand_w1_full = ModelInstanceScheduleCandidate(
        worker=w1,
        gpu_indexes=[0, 1],
        computed_resource_claim=ComputedResourceClaim(
            vram={0: int(80 * GIB * 0.9), 1: int(40 * GIB * 0.9)}, ram=4 * GIB
        ),
    )
    rv_with_cache = ResourceView(
        [], reservations={2: Allocated(ram=8 * GIB, vram={0: 20 * GIB})}
    )
    assert (
        evaluator._is_idle_homogeneous_full_node_cluster(
            [w1, w2], [], cand_w1_full, resource_view=rv_with_cache
        )
        is False
    )

    # Completely idle homogeneous cluster with full-node placement short-circuits.
    assert (
        evaluator._is_idle_homogeneous_full_node_cluster([w1, w2], [], cand_w1_full)
        is True
    )

    # Partially-occupied tighter GPU (e.g., 1 GiB embedding on 24 GiB L4 leaving
    # >=90% free) alongside an idle 80 GiB H100 must simulate Replica 2.
    w_80g = SimpleNamespace(
        id=10,
        name="w-h100",
        cluster_id=1,
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(
                    index=0, type="cuda", memory=SimpleNamespace(total=80 * GIB)
                )
            ]
        ),
    )
    w_24g = SimpleNamespace(
        id=11,
        name="w-l4",
        cluster_id=1,
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(
                    index=0, type="cuda", memory=SimpleNamespace(total=24 * GIB)
                )
            ]
        ),
    )
    small_embed = SimpleNamespace(
        worker_id=11,
        model_id=50,
        gpu_indexes=[0],
        gpu_type="cuda",
        computed_resource_claim=ComputedResourceClaim(vram={0: 1 * GIB}, ram=1 * GIB),
        distributed_servers=None,
        role=None,
        deleted_at=None,
    )
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand_80g = _candidate(vram_gib=80, weight_gib=15, pretrained_config=cfg)
    cand_80g.worker = w_80g
    cand_24g = _candidate(vram_gib=24, weight_gib=15, pretrained_config=cfg)
    cand_24g.worker = w_24g
    calls = 0

    async def _fake_find(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cand_24g, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=2,
    )
    candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=cand_80g,
        cluster_workers=[w_80g, w_24g],
        cluster_model_instances=[small_embed],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert calls == 1
    assert candidates == [cand_80g, cand_24g]


@pytest.mark.parametrize("tp", ["{{gpu_count}}", "{{TP_SIZE}}"])
def test_render_launch_args_uses_local_gpu_count_for_multinode_and_whole_card(tp):
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen-72b",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        run_command="vllm serve {{model_path}} --tensor-parallel-size " + tp,
        env={"TP_SIZE": "{{gpu_count}}"},
    )
    cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1", cluster_id=1),
        gpu_indexes=[0, 1, 2, 3],
        computed_resource_claim=ComputedResourceClaim(
            vram={i: int(80 * GIB * 0.9) for i in range(4)}, ram=8 * GIB
        ),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_indexes=[0, 1, 2, 3],
                computed_resource_claim=ComputedResourceClaim(
                    vram={i: int(80 * GIB * 0.9) for i in range(4)}, ram=8 * GIB
                ),
            )
        ],
    )
    template = evaluator._ResolvedLaunchTemplate(
        entrypoint_args=[],
        run_command=model.run_command,
        render_env=model.env,
        effective_env=model.env,
        backend_parameters=[],
    )
    args, resolvable = evaluator._render_launch_args(template, model, cand)
    assert resolvable is True
    assert "--tensor-parallel-size" in args
    assert args[args.index("--tensor-parallel-size") + 1] == "4"

    # Whole-card instance-type candidates leave gpu_indexes=None and encode card
    # count via computed_resource_claim.vram keys.
    whole_card_cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1", cluster_id=1),
        gpu_indexes=None,
        computed_resource_claim=ComputedResourceClaim(
            vram={i: int(80 * GIB * 0.9) for i in range(4)}, ram=8 * GIB
        ),
    )
    wc_args, wc_resolvable = evaluator._render_launch_args(
        template, model, whole_card_cand
    )
    assert wc_resolvable is True
    assert wc_args[wc_args.index("--tensor-parallel-size") + 1] == "4"


@pytest.mark.asyncio
async def test_sglang_single_gpu_floor_requires_uniform_cluster_spec(monkeypatch):
    # SGLang MemFractionStaticCalculator is non-monotonic across gpu_type and
    # gpu_mem (e.g., 32 GiB vs 36 GiB cuda, or 64 GiB cuda vs 64 GiB cann), so
    # single-GPU short-circuit only triggers when all GPUs share identical
    # (total, gpu_type).
    def _worker(wid: int, gpu_type: str, total_gib: int):
        return SimpleNamespace(
            id=wid,
            name=f"w-{wid}",
            cluster_id=1,
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(
                        index=0,
                        type=gpu_type,
                        memory=SimpleNamespace(total=total_gib * GIB),
                    )
                ]
            ),
        )

    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b",
        backend=BackendEnum.SGLANG,
        categories=[CategoryEnum.LLM],
        replicas=2,
    )

    # Case 1: Same VRAM size (64 GiB), different gpu_type (cuda vs cann).
    w_cuda, w_cann = _worker(1, "cuda", 64), _worker(2, "cann", 64)
    cand_cuda = _candidate(vram_gib=64, weight_gib=15, pretrained_config=cfg)
    cand_cuda.worker = w_cuda
    cand_cann = _candidate(vram_gib=64, weight_gib=15, pretrained_config=cfg)
    cand_cann.worker = w_cann
    calls = 0

    async def _fake_find_cann(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cand_cann, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find_cann)
    candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=cand_cuda,
        cluster_workers=[w_cuda, w_cann],
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert calls == 1
    assert candidates == [cand_cuda, cand_cann]

    # Case 2: Same gpu_type (cuda), non-monotonic VRAM sizes (32 GiB vs 36 GiB).
    w_32g, w_36g = _worker(3, "cuda", 32), _worker(4, "cuda", 36)
    cand_32g = _candidate(vram_gib=32, weight_gib=15, pretrained_config=cfg)
    cand_32g.worker = w_32g
    cand_36g = _candidate(vram_gib=36, weight_gib=15, pretrained_config=cfg)
    cand_36g.worker = w_36g
    calls_36g = 0

    async def _fake_find_36g(*args, **kwargs):
        nonlocal calls_36g
        calls_36g += 1
        return cand_36g, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find_36g)
    candidates_mixed_mem = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=cand_32g,
        cluster_workers=[w_32g, w_36g],
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert calls_36g == 1
    assert candidates_mixed_mem == [cand_32g, cand_36g]

    # Case 3: Uniform (64 GiB, cuda) cluster short-circuits with zero extra calls.
    w_cuda_2 = _worker(5, "cuda", 64)
    calls_uniform = 0

    async def _fail_if_called(*args, **kwargs):
        nonlocal calls_uniform
        calls_uniform += 1
        return cand_cuda, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fail_if_called)
    candidates_uniform = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=cand_cuda,
        cluster_workers=[w_cuda, w_cuda_2],
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert calls_uniform == 0
    assert candidates_uniform == [cand_cuda]


@pytest.mark.asyncio
async def test_short_context_model_skips_replica_simulation(monkeypatch):
    # Models whose native max context <= 8192 produce no recommendation on
    # Replica 1, so extra replica simulations must be skipped.
    cfg = _fake_config(max_pos=8192, layers=32, kv_heads=8, head_dim=128)
    cand_80g = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    calls = 0

    async def _fail_if_called(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cand_80g, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fail_if_called)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/short-ctx-8b",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=4,
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    async def _sim(is_at_floor=None):
        return await evaluator._simulate_replica_candidates(
            config=SimpleNamespace(),
            session=SimpleNamespace(),
            model=model,
            first_candidate=cand_80g,
            cluster_workers=[
                SimpleNamespace(
                    id=1,
                    name="w1",
                    cluster_id=1,
                    status=SimpleNamespace(
                        gpu_devices=[
                            SimpleNamespace(
                                index=0,
                                type="cuda",
                                memory=SimpleNamespace(total=80 * GIB),
                            )
                        ]
                    ),
                ),
                SimpleNamespace(
                    id=2,
                    name="w2",
                    cluster_id=1,
                    status=SimpleNamespace(
                        gpu_devices=[
                            SimpleNamespace(
                                index=0,
                                type="cuda",
                                memory=SimpleNamespace(total=24 * GIB),
                            )
                        ]
                    ),
                ),
            ],
            cluster_model_instances=[],
            resource_view=None,
            backend_families={},
            families_by_owner={},
            is_at_floor=is_at_floor,
        )

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand_80g,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        simulate_replicas=_sim,
    )
    assert calls == 0
    assert result.default_spec is None


@pytest.mark.asyncio
async def test_candidate_single_gpu_info_filters_by_gpu_type_on_mixed_vendor_worker(
    monkeypatch,
):
    # On mixed-vendor workers gpu.index restarts at 0 per gpu_type. A cuda:0
    # (80 GiB) candidate must not match rocm:0 (24 GiB) and falsely trigger the
    # cluster-floor short-circuit.
    w_mixed = SimpleNamespace(
        id=1,
        name="w-mixed",
        cluster_id=1,
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(
                    index=0, type="rocm", memory=SimpleNamespace(total=24 * GIB)
                ),
                SimpleNamespace(
                    index=0, type="cuda", memory=SimpleNamespace(total=80 * GIB)
                ),
            ]
        ),
    )
    w_cuda_40g = SimpleNamespace(
        id=2,
        name="w-cuda-40g",
        cluster_id=1,
        status=SimpleNamespace(
            gpu_devices=[
                SimpleNamespace(
                    index=0, type="cuda", memory=SimpleNamespace(total=40 * GIB)
                )
            ]
        ),
    )
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand_cuda_80g = _candidate(vram_gib=80, weight_gib=15, pretrained_config=cfg)
    cand_cuda_80g.worker = w_mixed
    cand_cuda_80g.gpu_type = "cuda"
    cand_cuda_40g = _candidate(vram_gib=40, weight_gib=15, pretrained_config=cfg)
    cand_cuda_40g.worker = w_cuda_40g
    cand_cuda_40g.gpu_type = "cuda"

    assert evaluator._candidate_single_gpu_info(cand_cuda_80g) == (80 * GIB, "cuda")

    calls = 0

    async def _fake_find(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cand_cuda_40g, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=2,
    )
    candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=cand_cuda_80g,
        cluster_workers=[w_mixed, w_cuda_40g],
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert calls == 1
    assert candidates == [cand_cuda_80g, cand_cuda_40g]


@pytest.mark.asyncio
async def test_builtin_auto_version_honors_custom_default_version_run_command(
    monkeypatch,
):
    from gpustack.schemas.inference_backend import BackendSourceEnum

    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    custom_default = SimpleNamespace(
        built_in_frameworks=None,
        run_command="vllm serve {{model_path}} --max-model-len=8192",
        entrypoint=None,
    )
    definition = SimpleNamespace(
        backend_source=BackendSourceEnum.BUILT_IN,
        default_run_command=None,
        default_entrypoint=None,
        version_configs=SimpleNamespace(root={"custom-v1": custom_default}),
        get_version_config=lambda v: (custom_default, "custom-v1"),
        get_container_entrypoint=lambda v: None,
        get_backend_env=lambda v: {},
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=definition)
    )
    fake_session = SimpleNamespace(exec=AsyncMock())

    # Auto version (backend_version=None) without explicit image_name resolves
    # the custom default_version and honors its run_command --max-model-len.
    model_auto = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        backend_version=None,
        image_name=None,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
    )
    res_auto = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model_auto,
        result=res_auto,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        session=fake_session,
    )
    assert res_auto.default_spec is None

    # Explicit image_name with backend_version=None mirrors worker _resolve_image
    # early return and ignores default_version's run_command.
    model_explicit_img = model_auto.model_copy(
        update={"image_name": "vllm/vllm-openai:custom"}
    )
    res_img = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model_explicit_img,
        result=res_img,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        session=fake_session,
    )
    assert res_img.default_spec is not None
    assert res_img.default_spec.backend_parameters == ["--max-model-len=131072"]


@pytest.mark.asyncio
async def test_asymmetric_gpu_selector_disables_idle_full_node_short_circuit(
    monkeypatch,
):
    from gpustack.schemas.models import GPUSelector

    def _worker_4gpu(wid: int):
        return SimpleNamespace(
            id=wid,
            name=f"w{wid}",
            cluster_id=1,
            status=SimpleNamespace(
                gpu_devices=[
                    SimpleNamespace(
                        index=i, type="cuda", memory=SimpleNamespace(total=80 * GIB)
                    )
                    for i in range(4)
                ]
            ),
        )

    workers = [_worker_4gpu(1), _worker_4gpu(2), _worker_4gpu(3)]
    cfg = _fake_config(max_pos=131072, layers=48, kv_heads=8, head_dim=128)
    cand_w1 = _candidate(vram_gib=80, weight_gib=40, num_gpus=4, pretrained_config=cfg)
    cand_w1.worker = workers[0]
    cand_split = _candidate(
        vram_gib=80, weight_gib=40, num_gpus=2, pretrained_config=cfg
    )
    cand_split.worker = workers[1]
    calls = 0

    async def _fake_find(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cand_split, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/qwen-32b",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=2,
        gpu_selector=GPUSelector(
            gpu_ids=[
                "w1:cuda:0",
                "w1:cuda:1",
                "w1:cuda:2",
                "w1:cuda:3",
                "w2:cuda:0",
                "w2:cuda:1",
                "w3:cuda:0",
                "w3:cuda:1",
            ],
            gpus_per_replica=4,
        ),
    )
    candidates = await evaluator._simulate_replica_candidates(
        config=SimpleNamespace(),
        session=SimpleNamespace(),
        model=model,
        first_candidate=cand_w1,
        cluster_workers=workers,
        cluster_model_instances=[],
        resource_view=None,
        backend_families={},
        families_by_owner={},
    )
    assert calls == 1
    assert candidates == [cand_w1, cand_split]


@pytest.mark.asyncio
async def test_pd_runtime_placeholders_quiet_and_preserves_none_owner(
    monkeypatch, caplog
):
    import logging

    seen_owners = []

    async def _fake_load_def(session, backend_name, owner_principal_id=None, **kwargs):
        seen_owners.append(owner_principal_id)
        return None

    monkeypatch.setattr(evaluator, "load_backend_definition", _fake_load_def)
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        owner_principal_id=None,
        backend_parameters=None,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        roles=[
            RoleSpec(
                name="prefill",
                replicas=1,
                run_command=(
                    "vllm serve {{model_path}} --host {{net_device}} "
                    "--port {{ports.kv}} --peer {{roles.decode.host}} "
                    "--endpoint {{ENDPOINT}}"
                ),
                env={"ENDPOINT": "{{roles.decode.host}}:{{ports.kv}}"},
            ),
            RoleSpec(name="decode", replicas=1),
            RoleSpec(name="router", replicas=1),
        ],
    )
    result = ModelEvaluationResult()
    with caplog.at_level(logging.WARNING, logger="gpustack.utils.template"):
        await evaluator._apply_context_length_evaluation(
            model=model,
            result=result,
            candidate=None,
            candidates_by_role={
                "prefill": [
                    _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
                ],
                "decode": [
                    _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
                ],
            },
            user_supplied_backend_parameters=False,
            backend_families={},
            session=SimpleNamespace(exec=AsyncMock()),
        )
    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=131072"]
    assert caplog.records == []
    assert seen_owners and all(owner is None for owner in seen_owners)


@pytest.mark.asyncio
async def test_is_at_floor_stops_when_simulated_replica_has_explicit_limit(
    monkeypatch,
):
    # If a simulated candidate renders an explicit context limit or becomes
    # unresolvable, _is_at_floor stops simulation immediately rather than
    # running the remaining replicas.
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand_1 = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    cand_2 = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)

    render_calls = 0
    real_render = evaluator._render_launch_args

    def _fake_render(template, spec, cand):
        nonlocal render_calls
        render_calls += 1
        if cand is cand_2:
            return ["--max-model-len=8192"], True
        return real_render(template, spec, cand)

    monkeypatch.setattr(evaluator, "_render_launch_args", _fake_render)
    find_calls = 0

    async def _fake_find(*args, **kwargs):
        nonlocal find_calls
        find_calls += 1
        return cand_2, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=5,
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    async def _sim(is_at_floor=None):
        return await evaluator._simulate_replica_candidates(
            config=SimpleNamespace(),
            session=SimpleNamespace(),
            model=model,
            first_candidate=cand_1,
            cluster_workers=[SimpleNamespace(id=1, name="w1", cluster_id=1)],
            cluster_model_instances=[],
            resource_view=None,
            backend_families={},
            families_by_owner={},
            is_at_floor=is_at_floor,
        )

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand_1,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        simulate_replicas=_sim,
    )
    assert find_calls == 1
    assert result.default_spec is None


def test_model_allocations_key_tracks_per_gpu_vram_occupancy():
    # On a mixed-GPU worker (80 GiB GPU0 + 24 GiB GPU1), occupying GPU0 must
    # change the evaluation cache key even when RAM claim is 0 so cached 128K
    # recommendations are never reused once only the 24 GiB card remains free.
    worker = SimpleNamespace(
        id=1,
        status=SimpleNamespace(memory=SimpleNamespace(is_unified_memory=False)),
    )
    mi_gpu0 = SimpleNamespace(
        worker_id=1,
        gpu_type="cuda",
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 72 * GIB}, ram=0),
        distributed_servers=None,
    )
    mi_gpu1 = SimpleNamespace(
        worker_id=1,
        gpu_type="cuda",
        gpu_indexes=[1],
        computed_resource_claim=ComputedResourceClaim(vram={1: 20 * GIB}, ram=0),
        distributed_servers=None,
    )
    key_idle = evaluator._model_allocations_key([worker], [], include_cpu=False)
    key_gpu0 = evaluator._model_allocations_key([worker], [mi_gpu0], include_cpu=False)
    key_gpu1 = evaluator._model_allocations_key([worker], [mi_gpu1], include_cpu=False)
    assert key_idle != key_gpu0
    assert key_gpu0 != key_gpu1
    assert key_gpu0[1]["vram"] == {"cuda:0": 72 * GIB}


@pytest.mark.parametrize(
    "change", [{"id": 2}, {"name": "renamed"}, {"owner_principal_id": 8}]
)
def test_model_allocations_key_tracks_who_holds_vram(change):
    # Refusal messages name the holders, so an equal claim by another instance
    # must not reuse the cached message.
    worker = SimpleNamespace(
        id=1,
        status=SimpleNamespace(memory=SimpleNamespace(is_unified_memory=False)),
    )
    holder = dict(
        id=1,
        name="holder",
        owner_principal_id=7,
        worker_id=1,
        gpu_type="cuda",
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(vram={0: 8 * GIB}, ram=0),
        distributed_servers=None,
    )

    def key(**fields):
        instance = SimpleNamespace(**{**holder, **fields})
        return evaluator._model_allocations_key([worker], [instance], include_cpu=False)

    assert key() == key()
    assert key() != key(**change)


@pytest.mark.asyncio
async def test_simulate_replica_candidates_truncation_caps_at_fallback(monkeypatch):
    # When replicas > 64 and all 64 simulated placements fit 128K without hitting
    # the cluster floor, simulation truncates and conservatively caps the shared
    # recommendation at 8K rather than extrapolating 128K to replica 65+.
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand_80g = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    calls = 0

    async def _fake_find(*args, **kwargs):
        nonlocal calls
        calls += 1
        return cand_80g, []

    monkeypatch.setattr(evaluator.scheduler, "find_candidate", _fake_find)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        replicas=65,
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    async def _sim(is_at_floor=None):
        return await evaluator._simulate_replica_candidates(
            config=SimpleNamespace(),
            session=SimpleNamespace(),
            model=model,
            first_candidate=cand_80g,
            cluster_workers=[SimpleNamespace(id=1, name="w1", cluster_id=1)],
            cluster_model_instances=[],
            resource_view=None,
            backend_families={},
            families_by_owner={},
            is_at_floor=is_at_floor,
        )

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand_80g,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        simulate_replicas=_sim,
    )
    assert calls == evaluator._MAX_CONTEXT_REPLICA_SIMULATIONS - 1
    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=8192"]


@pytest.mark.asyncio
async def test_builtin_auto_version_custom_default_uses_mp_parallelism(monkeypatch):
    # Built-in vLLM with Auto version whose custom default_version is 0.18.0-custom
    # launches MP dp_only on 2 nodes x 1 GPU (full weights per GPU), not Ray pp=2.
    from gpustack.schemas.inference_backend import BackendSourceEnum
    from gpustack.schemas.models import ModelInstanceSubordinateWorker

    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    weight_gib = 16
    vram_claim = int(weight_gib * GIB * 1.2) + 2 * GIB
    cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1", cluster_id=1),
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(
            vram={0: int(24 * GIB * 0.9)}, ram=4 * GIB
        ),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=2,
                gpu_indexes=[0],
                computed_resource_claim=ComputedResourceClaim(
                    vram={0: int(24 * GIB * 0.9)}, ram=4 * GIB
                ),
            )
        ],
        estimated_vram_claim=vram_claim,
        pretrained_config=cfg,
    )
    custom_default = SimpleNamespace(
        built_in_frameworks=None,
        run_command=None,
        entrypoint=None,
    )
    definition = SimpleNamespace(
        backend_source=BackendSourceEnum.BUILT_IN,
        default_run_command=None,
        default_entrypoint=None,
        version_configs=SimpleNamespace(root={"0.18.0-custom": custom_default}),
        get_version_config=lambda v: (custom_default, "0.18.0-custom"),
        get_container_entrypoint=lambda v: None,
        get_backend_env=lambda v: {},
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=definition)
    )
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b",
        backend=BackendEnum.VLLM,
        backend_version=None,
        image_name=None,
        categories=[CategoryEnum.LLM],
        backend_parameters=None,
    )
    result = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
        session=SimpleNamespace(exec=AsyncMock()),
    )
    # Under MP dp_only (tp=1, pp=1): 24*0.9 - (16*1.05 + 2) = 2.8 GiB KV -> 8192.
    # Under Ray (tp=1, pp=2): half weights & half KV per GPU -> would recommend 65536.
    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == ["--max-model-len=8192"]


@pytest.mark.asyncio
async def test_vllm_config_yaml_in_run_command_skips_recommendation():
    cfg = _fake_config(max_pos=131072, layers=32, kv_heads=8, head_dim=128)
    cand = _candidate(vram_gib=80, weight_gib=8.5, pretrained_config=cfg)
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/llama-8b-fp8",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.LLM],
        run_command="vllm serve {{model_path}} --config /etc/vllm/serve.yaml",
        backend_parameters=None,
    )
    result = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )
    assert result.default_spec is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vram_gib,expected_params",
    [
        (16, ["--max-model-len=8192"]),
        (8, ["--max-model-len=4096"]),
    ],
)
async def test_apply_context_length_evaluation_populates_vllm_speech_to_text_default(
    vram_gib, expected_params
):
    import json
    from pathlib import Path
    from gpustack.utils.model_config import safe_pretrained_config_from_dict

    fixture = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "model_configs"
        / "catalog"
        / "Qwen3-ASR-1.7B.json"
    )
    cfg = safe_pretrained_config_from_dict(json.loads(fixture.read_text()))
    vram_claim = int(4.375 * GIB * 1.2) + 512 * 1024**2
    cand = ModelInstanceScheduleCandidate(
        worker=SimpleNamespace(id=1, name="w1", cluster_id=1),
        gpu_indexes=[0],
        computed_resource_claim=ComputedResourceClaim(
            vram={0: int(vram_gib * GIB * 0.9)},
            ram=4 * GIB,
        ),
        estimated_vram_claim=vram_claim,
        pretrained_config=cfg,
    )
    model = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3-ASR-1.7B",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.SPEECH_TO_TEXT],
        backend_parameters=None,
    )
    result = ModelEvaluationResult()

    await evaluator._apply_context_length_evaluation(
        model=model,
        result=result,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )

    assert result.default_spec is not None
    assert result.default_spec.backend_parameters == expected_params


@pytest.mark.asyncio
async def test_apply_context_length_evaluation_skips_whisper_and_omni_stt():
    whisper_cfg = SimpleNamespace(
        num_hidden_layers=32,
        num_attention_heads=20,
        num_key_value_heads=20,
        head_dim=64,
        max_target_positions=448,
        torch_dtype="float16",
    )
    cand = _candidate(vram_gib=16, weight_gib=3.0, pretrained_config=whisper_cfg)
    whisper = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="openai/whisper-large-v3",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.SPEECH_TO_TEXT],
        backend_parameters=None,
    )
    result_whisper = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=whisper,
        result=result_whisper,
        candidate=cand,
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )
    assert result_whisper.default_spec is None

    omni_stt = ModelSpec(
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="Qwen/Qwen3-ASR-1.7B",
        backend=BackendEnum.VLLM,
        categories=[CategoryEnum.SPEECH_TO_TEXT],
        backend_parameters=["--omni"],
    )
    result_omni = ModelEvaluationResult()
    await evaluator._apply_context_length_evaluation(
        model=omni_stt,
        result=result_omni,
        candidate=_candidate(vram_gib=16, weight_gib=4.4),
        candidates_by_role=None,
        user_supplied_backend_parameters=False,
        backend_families={},
    )
    assert result_omni.default_spec is None
