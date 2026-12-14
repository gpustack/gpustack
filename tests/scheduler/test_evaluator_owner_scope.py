"""Owner stamping on ModelSpec: response-hidden, cache-partitioning."""

import pytest

from gpustack.scheduler.evaluator import make_hashable_key
from gpustack.schemas.model_sets import ModelSpec


def make_spec(owner_principal_id=None) -> ModelSpec:
    return ModelSpec(
        source="huggingface",
        huggingface_repo_id="Qwen/Qwen2.5-7B-Instruct",
        backend="vLLM",
        replicas=1,
        owner_principal_id=owner_principal_id,
    )


def test_owner_principal_id_excluded_from_serialization():
    """The UI merges the evaluation result's default_spec back into the
    model-create payload; ModelCreate.owner_principal_id is a
    non-nullable int, so the stamped field must never be serialized
    (echoing null produces a 422 on deploy)."""
    spec = make_spec(owner_principal_id=42)
    assert "owner_principal_id" not in spec.model_dump(mode="json")
    # Internal consumers still read it, and copies keep it.
    assert spec.owner_principal_id == 42
    assert spec.model_copy().owner_principal_id == 42


def test_owner_principal_id_partitions_evaluation_cache():
    """Excluded from model_dump, so the cache key must add it
    explicitly — otherwise one Org's cached evaluation result would be
    served to another."""
    key_platform = make_hashable_key(make_spec(), [])
    key_org_a = make_hashable_key(make_spec(owner_principal_id=42), [])
    key_org_b = make_hashable_key(make_spec(owner_principal_id=7), [])
    assert len({key_platform, key_org_a, key_org_b}) == 3
    # Same owner, same spec → stable key.
    assert key_org_a == make_hashable_key(make_spec(owner_principal_id=42), [])


@pytest.mark.asyncio
@pytest.mark.parametrize('projection', ['model', 'spec'])
async def test_input_revalidation_uses_the_model_owner_without_an_explicit_scope(
    monkeypatch, projection
):
    from unittest.mock import AsyncMock
    from gpustack.scheduler.evaluator import evaluate_model_input
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import (
        BackendEnum,
        Model,
        DisaggregationSpec,
        RoleSpec,
        SourceEnum,
    )

    model = Model(
        name='pd',
        source=SourceEnum.LOCAL_PATH,
        local_path='/model',
        backend='engine-custom',
        owner_principal_id=42,
        roles=[
            RoleSpec(name='prefill'),
            RoleSpec(name='decode'),
            RoleSpec(
                name='router',
                backend='Custom',
                image_name='custom/router:1',
                run_command='router --port {{port}}',
            ),
        ],
        disaggregation=DisaggregationSpec(mode='custom'),
    )
    if projection == 'spec':
        model = ModelSpec(**model.model_dump())
    platform = InferenceBackend(backend_name='engine-custom', backend_family=None)
    owner = InferenceBackend(
        backend_name='engine-custom',
        owner_principal_id=42,
        backend_family=BackendEnum.VLLM,
    )
    lookup = AsyncMock(
        side_effect=lambda session, fields: (
            owner if fields['owner_principal_id'] == 42 else platform
        )
    )
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)
    assert await evaluate_model_input(None, model) == (True, [])
    assert [call.args[1]['owner_principal_id'] for call in lookup.call_args_list] == [
        None,
        42,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("catalog_default", [False, True])
async def test_evaluation_cache_tracks_resolved_family_changes(
    monkeypatch, catalog_default
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from gpustack.api.tenant import TenantContext
    from gpustack.schemas.catalog_source import CatalogModelEntry, reconcile_catalog
    from gpustack.routes.model_evaluations import create_model_evaluation
    from gpustack.scheduler import evaluator
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.model_evaluations import ModelEvaluationRequest
    from gpustack.schemas.models import BackendEnum, get_backend_family

    owner = InferenceBackend(
        backend_name="vendor-vllm",
        owner_principal_id=42,
        backend_family=BackendEnum.VLLM,
    )
    foreign = InferenceBackend(
        backend_name="vendor-vllm",
        owner_principal_id=7,
        backend_family=BackendEnum.SGLANG,
    )
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[owner, foreign])
    )
    monkeypatch.setattr(evaluator, "evaluate_cache", {})
    monkeypatch.setattr(evaluator, "evaluate_model_limiter", evaluator.AsyncLimiter(50))
    monkeypatch.setattr(evaluator, "cache_instances_in", AsyncMock(return_value=[]))
    recipe = make_spec().model_copy(update={"backend": "vendor-vllm"})
    monkeypatch.setattr(
        evaluator,
        "get_catalog_spec_by_source_key",
        AsyncMock(return_value=recipe if catalog_default else None),
    )
    monkeypatch.setattr(evaluator.Worker, "all_by_fields", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        evaluator.ModelInstance, "all_by_fields", AsyncMock(return_value=[])
    )
    families = []

    async def evaluate(_config, _session, spec, *_args, **_kwargs):
        families.append(get_backend_family(spec, _kwargs["backend_families"]))
        return evaluator.ModelEvaluationResult()

    monkeypatch.setattr(evaluator, "evaluate_model", evaluate)

    async def run():
        model = make_spec(owner_principal_id=7).model_copy(
            update={"backend": None if catalog_default else "vendor-vllm"}
        )
        response = await create_model_evaluation(
            SimpleNamespace(
                app=SimpleNamespace(state=SimpleNamespace(server_config=None))
            ),
            None,
            TenantContext(
                user=None,
                is_platform_admin=False,
                current_principal_id=42,
                org_role=None,
            ),
            ModelEvaluationRequest(model_specs=[model]),
        )
        assert model.owner_principal_id == 42
        return response.results[0]

    first = await run()
    assert await run() is first
    assert evaluator.get_catalog_spec_by_source_key.await_count == 1
    owner.backend_family = None
    await InferenceBackend._invalidate_cached_all()
    assert await run() is not first
    if catalog_default:
        recipe.backend = BackendEnum.VLLM

        monkeypatch.setattr(CatalogModelEntry, "all", AsyncMock(return_value=[]))
        await reconcile_catalog(AsyncMock(), [])
        await run()
    assert families == [BackendEnum.VLLM, "vendor-vllm"] + (
        [BackendEnum.VLLM] if catalog_default else []
    )


@pytest.mark.asyncio
async def test_evaluation_binds_existing_distributed_allocation_in_its_own_org(
    monkeypatch,
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from gpustack.scheduler import evaluator
    from gpustack.schemas.inference_backend import InferenceBackend
    from gpustack.schemas.models import BackendEnum, Model, get_backend_family

    existing = Model.model_validate(
        make_spec().model_dump(),
        update={"id": 11, "name": "existing", "owner_principal_id": 7},
    )
    existing.owner_principal_id = 7
    existing.backend = "vendor"
    instance = SimpleNamespace(
        id=23,
        worker_id=None,
        role=None,
        model=existing,
        distributed_servers=SimpleNamespace(
            subordinate_workers=[SimpleNamespace(worker_id=2)]
        ),
    )
    definition = InferenceBackend(
        backend_name="vendor", owner_principal_id=7, backend_family=BackendEnum.VLLM
    )
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[definition])
    )
    monkeypatch.setattr(evaluator.Worker, "all_by_fields", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        evaluator.ModelInstance, "all_by_fields", AsyncMock(return_value=[instance])
    )
    monkeypatch.setattr(
        evaluator.scheduler,
        "prioritize_workers_with_model_files",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(evaluator, "evaluate_cache", {})
    monkeypatch.setattr(evaluator, "cache_instances_in", AsyncMock(return_value=[]))
    monkeypatch.setattr(evaluator, "set_default_spec", AsyncMock(return_value=False))
    evaluate = AsyncMock(return_value=evaluator.ModelEvaluationResult())
    monkeypatch.setattr(evaluator, "evaluate_model", evaluate)
    for family in [BackendEnum.VLLM, BackendEnum.SGLANG]:
        definition.backend_family = family
        await evaluator.evaluate_models(None, None, [make_spec(owner_principal_id=42)])
        scoped = evaluate.await_args.kwargs["families_by_owner"]
        assert (
            get_backend_family(existing, scoped[existing.owner_principal_id]) == family
        )
        assert get_backend_family(existing, {}) == existing.backend
    assert evaluate.await_count == 2
