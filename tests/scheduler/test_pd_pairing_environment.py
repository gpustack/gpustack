"""Model metadata settles conditional NIXL admission factors before placement."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.scheduler import scheduler
from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    Model,
    PDModeEnum,
    RoleSpec,
    SourceEnum,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "variable,prefill,decode,config,message",
    [
        ("VLLM_MLA_DISABLE", "0", "1", {"kv_lora_rank": 512}, "VLLM_MLA_DISABLE"),
        (
            "VLLM_SSM_CONV_STATE_LAYOUT",
            "SD",
            "SD",
            {"layer_types": ["linear_attention", "full_attention"]},
            "VLLM_SSM_CONV_STATE_LAYOUT",
        ),
        (
            "VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE",
            "0",
            "1",
            {"attention_chunk_size": 8192},
            "hybrid KV cache manager",
        ),
    ],
)
@pytest.mark.parametrize("independent", [False, True])
async def test_metadata_rejects_incompatible_role_environments(
    monkeypatch, variable, prefill, decode, config, message, independent
):
    pretrained = SimpleNamespace(architectures=["Qwen3ForCausalLM"], **config)
    monkeypatch.setattr(
        scheduler, "evaluate_diffusion_model", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(
        scheduler,
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=pretrained),
    )
    model = Model(
        name="pairing",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        backend_version="0.29.0",
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        roles=[
            RoleSpec(name="prefill", env={variable: prefill}),
            RoleSpec(name="decode", env={variable: decode}),
        ],
    )
    backend_families = {}
    if independent:
        model.backend = "vendor-prefill"
        model.roles[0].backend = "vendor-prefill-role"
        model.roles[0].backend_version = "0.29.0"
        model.roles[1].backend = "vendor-decode"
        model.roles[1].backend_version = "0.29.0"
        backend_families = {
            "vendor-prefill-role": BackendEnum.VLLM,
            "vendor-decode": BackendEnum.VLLM,
        }

    if independent and variable != "VLLM_MLA_DISABLE":
        # An opaque version cannot establish version-dependent state layouts.
        await scheduler.evaluate_pretrained_config(
            model, backend_families=backend_families
        )
        from gpustack.validation.pd.environment import environment_pairing_factors
        from gpustack.validation.pd.parameters import UNDECIDABLE

        factors = environment_pairing_factors(
            model, pretrained_config=pretrained, backend_families=backend_families
        )
        assert any(factor.verdict == UNDECIDABLE for factor in factors)
    else:
        with pytest.raises(ValueError, match=message):
            await scheduler.evaluate_pretrained_config(
                model, backend_families=backend_families
            )
    if independent:
        evaluated = scheduler.get_pretrained_config_with_workers.call_args.args[0]
        assert evaluated.backend == "vendor-prefill-role"
        assert model.backend == "vendor-prefill"


@pytest.mark.asyncio
async def test_skip_evaluation_avoids_metadata_loaded_only_for_pairing(monkeypatch):
    model = Model(
        name="pairing",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        backend_version="0.29.0",
        backend_parameters=['--hf-overrides={"architectures":["Qwen3ForCausalLM"]}'],
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        roles=[
            RoleSpec(name="prefill", env={"VLLM_MLA_DISABLE": "0"}),
            RoleSpec(name="decode", env={"VLLM_MLA_DISABLE": "1"}),
        ],
    )
    monkeypatch.setattr(
        scheduler, "evaluate_diffusion_model", AsyncMock(return_value=False)
    )
    loader = AsyncMock(return_value=SimpleNamespace(kv_lora_rank=512))
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", loader)

    await scheduler.evaluate_pretrained_config(model)

    loader.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pairing_failure,skip_evaluation", [(True, False), (False, False), (True, True)]
)
async def test_evaluation_blocks_incompatible_pairs_but_preserves_metadata_fallback(
    monkeypatch, pairing_failure, skip_evaluation
):
    from datetime import datetime, timezone
    from unittest.mock import MagicMock
    from gpustack.schemas.models import ModelInstanceStateEnum

    now = datetime.now(timezone.utc)
    instance = SimpleNamespace(
        id=1,
        model_id=1,
        name="pd-prefill",
        worker_id=None,
        state=ModelInstanceStateEnum.PENDING,
        distributed_servers=None,
        created_at=now,
        updated_at=now,
    )
    model = Model(
        name="pd",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/model",
        backend="vLLM",
        backend_version="0.29.0",
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"} if skip_evaluation else None,
        disaggregation=DisaggregationSpec(mode=PDModeEnum.VLLM_NIXL),
        roles=[
            RoleSpec(name="prefill", env={"VLLM_MLA_DISABLE": "0"}),
            RoleSpec(name="decode", env={"VLLM_MLA_DISABLE": "1"}),
        ],
    )
    context = MagicMock()
    monkeypatch.setattr(scheduler, "async_session", lambda: context)
    monkeypatch.setattr(
        scheduler.ModelInstance, "one_by_id", AsyncMock(return_value=instance)
    )
    monkeypatch.setattr(scheduler.Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(scheduler.Worker, "all", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        scheduler, "prioritize_workers_with_model_files", AsyncMock(return_value=[])
    )
    updates = AsyncMock()
    monkeypatch.setattr(
        scheduler,
        "ModelInstanceService",
        lambda session: SimpleNamespace(update=updates),
    )
    monkeypatch.setattr(
        scheduler, "ModelService", lambda session: SimpleNamespace(update=AsyncMock())
    )
    monkeypatch.setattr(
        scheduler, "evaluate_diffusion_model", AsyncMock(return_value=False)
    )
    loader = AsyncMock(
        return_value=SimpleNamespace(
            architectures=["Qwen3ForCausalLM"], kv_lora_rank=512
        )
    )
    if not pairing_failure:
        loader.side_effect = ValueError("metadata unavailable")
    monkeypatch.setattr(scheduler, "get_pretrained_config_with_workers", loader)
    runner = scheduler.Scheduler.__new__(scheduler.Scheduler)
    runner._queue = SimpleNamespace(put=AsyncMock())
    await runner._evaluate(instance)
    loader.assert_awaited_once()
    if pairing_failure and not skip_evaluation:
        runner._queue.put.assert_not_awaited()
        assert instance.state == ModelInstanceStateEnum.ERROR
        assert "VLLM_MLA_DISABLE" in instance.state_message
    else:
        runner._queue.put.assert_awaited_once_with(instance)
        assert instance.state == ModelInstanceStateEnum.ANALYZING


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vllm-nixl", "sglang-nixl"])
async def test_group_scheduler_binds_scoped_families_before_placement(
    monkeypatch, mode
):
    from unittest.mock import MagicMock

    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstance,
        ModelInstanceSubordinateWorker,
        get_backend_family,
    )

    model = Model(
        id=1,
        name="pd",
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend="vendor-prefill",
        owner_principal_id=42,
        disaggregation=DisaggregationSpec(mode=mode),
        roles=[
            RoleSpec(name="prefill"),
            RoleSpec(name="decode", backend="vendor-decode"),
            RoleSpec(name="router", backend="vendor-router"),
        ],
    )
    family = BackendEnum.VLLM if mode == "vllm-nixl" else BackendEnum.SGLANG
    other_family = (
        BackendEnum.SGLANG if family == BackendEnum.VLLM else BackendEnum.VLLM
    )
    monkeypatch.setattr(
        InferenceBackend,
        "cached_all",
        AsyncMock(
            return_value=[
                InferenceBackend(
                    backend_name=name,
                    backend_family=declared,
                    owner_principal_id=owner,
                )
                for name, declared, owner in (
                    ("vendor-prefill", family, None),
                    ("vendor-decode", family, 42),
                    ("vendor-decode", other_family, 99),
                    ("vendor-decode", None, 100),
                    ("vendor-router", family, 42),
                )
            ]
        ),
    )
    instance = SimpleNamespace(id=1, model_id=1, name="pd-prefill")
    existing = [
        ModelInstance(
            id=owner,
            model_id=owner,
            model=Model(
                id=owner,
                owner_principal_id=owner,
                source=SourceEnum.LOCAL_PATH,
                local_path="/model",
                backend=BackendEnum.ASCEND_MINDIE,
                roles=[RoleSpec(name="decode", backend="vendor-decode")],
            ),
            role="decode",
            worker_id=1,
            distributed_servers=DistributedServers(
                subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
            ),
        )
        for owner in (99, 100)
    ]
    monkeypatch.setattr(scheduler, "async_session", MagicMock())
    ready_worker = SimpleNamespace(
        id=1, name="w1", state=scheduler.WorkerStateEnum.READY, labels={}
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_fields", AsyncMock(return_value=[ready_worker])
    )
    monkeypatch.setattr(
        scheduler.Worker, "all_by_ids", AsyncMock(return_value=[ready_worker])
    )
    monkeypatch.setattr(Model, "one_by_id", AsyncMock(return_value=model))
    monkeypatch.setattr(ModelInstance, "one_by_id", AsyncMock(return_value=instance))
    monkeypatch.setattr(
        ModelInstance, "all", AsyncMock(return_value=[instance, *existing])
    )

    async def place(
        _session, spec, _instance, _workers, allocations, *, families_by_owner, holds
    ):
        assert spec is model and holds is None
        assert [
            get_backend_family(spec, families_by_owner[spec.owner_principal_id], role)
            for role in spec.roles
        ] == [
            family,
            family,
            "vendor-router",
        ]
        assert spec.backend == "vendor-prefill"
        assert spec.roles[1].backend == "vendor-decode"
        assert [
            get_backend_family(
                row.model,
                families_by_owner[row.model.owner_principal_id],
                row.model.roles[0],
            )
            for row in allocations[1:]
        ] == [other_family, "vendor-decode"]
        return True

    runner = scheduler.Scheduler.__new__(scheduler.Scheduler)
    runner._try_schedule_group = AsyncMock(side_effect=place)
    await runner._schedule_one(instance)
    runner._try_schedule_group.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,backend,coordinated",
    [
        ("prefill", "vendor-vllm", True),
        ("decode", "vendor-sglang", True),
        ("decode", "Custom", False),
        ("router", "vendor-vllm", False),
    ],
)
async def test_group_candidate_records_the_effective_engine_coordination(
    role, backend, coordinated
):
    from gpustack.schemas.models import (
        DistributedServerCoordinateModeEnum,
        ModelInstance,
        ModelInstanceSubordinateWorker,
    )

    model = Model(
        id=1,
        name="pd",
        source=SourceEnum.LOCAL_PATH,
        local_path="/model",
        backend="vendor-vllm",
        roles=[RoleSpec(name=role, backend=backend if role == "decode" else None)],
        disaggregation=DisaggregationSpec(mode="custom"),
    )
    backend_families = {
        "vendor-vllm": BackendEnum.VLLM,
        "vendor-sglang": BackendEnum.SGLANG,
    }
    instance = ModelInstance(id=1, role=role, backend=backend)
    worker = SimpleNamespace(
        id=1, name="w1", ip="127.0.0.1", advertise_address=None, ifname=None
    )
    candidate = SimpleNamespace(
        worker=worker,
        computed_resource_claim=None,
        gpu_type="cuda" if role != "router" else None,
        gpu_indexes=[0] if role != "router" else [],
        gpu_addresses=None,
        subordinate_workers=(
            [ModelInstanceSubordinateWorker(worker_id=2, gpu_indexes=[0])]
            if role != "router"
            else None
        ),
    )
    assert await scheduler.apply_candidate_to_instance(
        None,
        model,
        instance,
        candidate,
        commit=False,
        admission={1: instance},
        backend_families=backend_families,
    )
    assert (
        instance.distributed_servers.mode
        == DistributedServerCoordinateModeEnum.INITIALIZE_LATER
    ) is coordinated
    assert instance.backend == backend
    assert model.backend == "vendor-vllm"
