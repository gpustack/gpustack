"""Target-derived context length synchronization for ``ModelRoute.meta``.

Verifies that both manually created routes (``created_model_id`` is NULL) and
auto-created routes always publish the context length their live deployment
targets can actually serve, across model updates, target changes, and route
reconciliation.
"""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.config.config import Config, GatewayModeEnum
from gpustack.routes import models as models_module
from gpustack.routes.model_routes import _refresh_route_lb_mode
from gpustack.routes.plugins.capability_policy import CapabilityPolicy
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
    OpenAIConfig,
)
from gpustack.schemas.model_routes import (
    ModelRoute,
    ModelRouteTarget,
    TargetStateEnum,
)
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelInstance,
    ModelUpdate,
    PDRevisionState,
    RoleSpec,
    SourceEnum,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.bus import Event, EventType
from gpustack.server.controllers import (
    ModelRouteController,
    sync_categories_and_meta,
)
from gpustack.server.route_context_length import (
    derive_route_context_length,
    refresh_route_context_length,
    sync_target_routes_context_length,
)


@pytest_asyncio.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Principal.__table__.create)
        await conn.run_sync(Model.__table__.create)
        await conn.run_sync(ModelInstance.__table__.create)
        await conn.run_sync(ModelRoute.__table__.create)
        await conn.run_sync(ModelRouteTarget.__table__.create)
        await conn.run_sync(ModelProvider.__table__.create)
        await conn.run_sync(CapabilityPolicy.__table__.create)

    async def seed(*rows):
        async with AsyncSession(engine) as writer:
            writer.add(Principal(id=1, name="default", kind=PrincipalType.ORG))
            for row in rows:
                writer.add(row)
            await writer.commit()

    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.seed = seed
        yield session
    await engine.dispose()


def _model(
    id: int = 1,
    name: str = "qwen",
    backend: str = BackendEnum.VLLM.value,
    meta=None,
    categories=None,
) -> Model:
    return Model(
        id=id,
        name=name,
        replicas=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        owner_principal_id=1,
        backend=backend,
        categories=["llm"] if categories is None else categories,
        meta={} if meta is None else meta,
    )


def _route(
    id: int = 1,
    name: str = "qwen-route",
    created_model_id=None,
    meta=None,
    categories=None,
) -> ModelRoute:
    return ModelRoute(
        id=id,
        name=name,
        created_model_id=created_model_id,
        owner_principal_id=1,
        categories=["llm"] if categories is None else categories,
        meta={} if meta is None else meta,
    )


def _target(
    id: int = 1,
    route_id: int = 1,
    model_id=1,
    provider_id=None,
    state: TargetStateEnum = TargetStateEnum.ACTIVE,
) -> ModelRouteTarget:
    return ModelRouteTarget(
        id=id,
        name=f"target-{id}",
        route_name="qwen-route",
        route_id=route_id,
        model_id=model_id,
        provider_id=provider_id,
        weight=100,
        state=state,
    )


def _provider(id: int = 1) -> ModelProvider:
    return ModelProvider(
        id=id,
        name="openai",
        owner_principal_id=1,
        config=OpenAIConfig.model_validate(
            {"type": ModelProviderTypeEnum.OPENAI.value}
        ),
    )


@pytest.mark.asyncio
async def test_manual_route_replaces_stale_max_model_len_from_target_model(db):
    """A manually created route (created_model_id is NULL) picks up its
    deployment target's real context length without altering categories or
    unrelated meta keys."""
    await db.seed(
        _model(id=1, meta={"max_model_len": 262144}),
        _route(
            id=1,
            created_model_id=None,
            categories=["llm"],
            meta={"max_model_len": 1048576, "lb_mode": "weighted"},
        ),
        _target(id=1, route_id=1, model_id=1),
    )

    await sync_target_routes_context_length(db, model_id=1)

    route = await ModelRoute.one_by_id(db, 1)
    assert route.categories == ["llm"]
    assert route.meta == {"lb_mode": "weighted", "max_model_len": 262144}


@pytest.mark.asyncio
async def test_multi_target_route_uses_minimum_among_known_active_deployments(db):
    """When one active target reports context length and another has empty meta,
    the known value is published; once the second reports a smaller length, the
    route converges to the minimum."""
    await db.seed(
        _model(id=1, name="m1", meta={"max_model_len": 262144}),
        _model(id=2, name="m2", meta={}),
        _route(id=1, created_model_id=None, meta={"max_model_len": 1048576}),
        _target(id=1, route_id=1, model_id=1, state=TargetStateEnum.ACTIVE),
        _target(id=2, route_id=1, model_id=2, state=TargetStateEnum.ACTIVE),
    )

    await refresh_route_context_length(db, 1)
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 262144}

    m2 = await Model.one_by_id(db, 2)
    await m2.update(db, {"meta": {"max_model_len": 65536}}, auto_commit=True)

    await sync_target_routes_context_length(db, model_id=2)
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 65536}


@pytest.mark.asyncio
async def test_active_targets_take_precedence_over_unavailable_targets(db):
    """Unavailable targets do not serve traffic and must not constrain or mask
    active targets; when no target is active yet, live deployment targets are
    used."""
    await db.seed(
        _model(id=1, name="active-model", meta={"max_model_len": 262144}),
        _model(id=2, name="down-model", meta={"max_model_len": 32768}),
        _route(id=1, created_model_id=None, meta={}),
        _target(id=1, route_id=1, model_id=1, state=TargetStateEnum.ACTIVE),
        _target(id=2, route_id=1, model_id=2, state=TargetStateEnum.UNAVAILABLE),
    )

    assert await derive_route_context_length(db, 1) == 262144

    # Active target without meta must not borrow an unavailable target's length.
    m1 = await Model.one_by_id(db, 1)
    await m1.update(db, {"meta": {}}, auto_commit=True)
    assert await derive_route_context_length(db, 1) is None

    # When all deployment targets are unavailable, fall back to live targets.
    t1 = await ModelRouteTarget.one_by_id(db, 1)
    await t1.update(db, {"state": TargetStateEnum.UNAVAILABLE}, auto_commit=True)
    assert await derive_route_context_length(db, 1) == 32768


@pytest.mark.asyncio
async def test_preserves_route_context_key_when_no_deployment_target_reports_one(db):
    """When no selected deployment target reports a context length (e.g. a
    custom backend that omits runtime metadata), an operator-configured value
    on ``route.meta`` is preserved instead of erased."""
    await db.seed(
        _model(id=1, backend=BackendEnum.CUSTOM.value, meta={}),
        _route(
            id=1,
            created_model_id=None,
            meta={"max_model_len": 128000, "lb_mode": "weighted"},
        ),
        _target(id=1, route_id=1, model_id=1),
    )

    changed = await refresh_route_context_length(db, 1)
    assert changed is False
    assert (await ModelRoute.one_by_id(db, 1)).meta == {
        "max_model_len": 128000,
        "lb_mode": "weighted",
    }


@pytest.mark.asyncio
async def test_provider_only_route_keeps_existing_meta(db):
    await db.seed(
        _provider(id=1),
        _route(id=1, created_model_id=None, meta={"max_model_len": 128000}),
        _target(id=1, route_id=1, model_id=None, provider_id=1),
    )

    changed = await refresh_route_context_length(db, 1)
    assert changed is False
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 128000}


@pytest.mark.asyncio
async def test_mixed_backends_normalize_and_strip_stale_context_keys(db):
    await db.seed(
        _model(
            id=1,
            name="vllm-model",
            backend=BackendEnum.VLLM.value,
            meta={"n_ctx": 4096, "n_slot": 1, "max_model_len": 262144},
        ),
        _model(
            id=2,
            name="llama-model",
            backend="llama.cpp",
            meta={"n_ctx": 16384, "n_slot": 2},
        ),
        _route(
            id=1,
            created_model_id=None,
            meta={"n_ctx": 65536, "n_slot": 1, "max_total_tokens": 999999},
        ),
        _target(id=1, route_id=1, model_id=1),
        _target(id=2, route_id=1, model_id=2),
    )

    await refresh_route_context_length(db, 1)
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 8192}


@pytest.mark.asyncio
async def test_auto_created_route_sync_agrees_with_multi_target_minimum(db):
    """``sync_categories_and_meta`` on the creator model and
    ``refresh_route_context_length`` compute the same context length so neither
    writer fights the other."""
    await db.seed(
        _model(id=1, name="creator", meta={"max_model_len": 262144}),
        _model(id=2, name="smaller", meta={"max_model_len": 65536}),
        _route(id=1, created_model_id=1, categories=[], meta={}),
        _target(id=1, route_id=1, model_id=1),
        _target(id=2, route_id=1, model_id=2),
    )

    creator = await Model.one_by_id(db, 1)
    await sync_categories_and_meta(
        db, creator, Event(type=EventType.UPDATED, data=creator)
    )

    route = await ModelRoute.one_by_id(db, 1)
    assert route.categories == ["llm"]
    assert route.meta == {"max_model_len": 65536}
    assert await refresh_route_context_length(db, 1) is False


@pytest.mark.asyncio
async def test_route_controller_sync_targets_heals_stale_context_length(db, tmp_path):
    await db.seed(
        _model(id=1, meta={"max_model_len": 262144}),
        _route(
            id=1,
            created_model_id=None,
            meta={"max_model_len": 1048576},
        ),
        _target(id=1, route_id=1, model_id=1, state=TargetStateEnum.ACTIVE),
    )

    route = await ModelRoute.one_by_id(db, 1)
    await route.update(db, {"targets": 1, "ready_targets": 1}, auto_commit=True)

    controller = ModelRouteController(
        Config(gateway_mode=GatewayModeEnum.disabled, data_dir=str(tmp_path))
    )
    updated = await controller._sync_targets(
        db, Event(type=EventType.UPDATED, data=route)
    )

    assert updated is True
    refreshed = await ModelRoute.one_by_id(db, 1)
    assert refreshed.meta == {"max_model_len": 262144}

    # Second pass is a no-op once converged.
    assert (
        await controller._sync_targets(
            db, Event(type=EventType.UPDATED, data=refreshed)
        )
        is False
    )


@pytest.mark.asyncio
async def test_api_post_write_refresh_updates_route_context_length(db):
    """The synchronous post-write refresh called after route/target API edits
    converges ``route.meta["max_model_len"]`` immediately."""
    await db.seed(
        _model(id=1, meta={"max_model_len": 262144}),
        _route(id=1, created_model_id=None, meta={"max_model_len": 1048576}),
        _target(id=1, route_id=1, model_id=1, state=TargetStateEnum.UNAVAILABLE),
    )

    await _refresh_route_lb_mode(db, 1)

    route = await ModelRoute.one_by_id(db, 1)
    assert route.meta["max_model_len"] == 262144


@pytest.mark.asyncio
async def test_soft_deleted_targets_are_excluded_from_context_derivation(db):
    deleted_target = _target(id=2, route_id=1, model_id=2)
    deleted_target.deleted_at = datetime.now(timezone.utc).replace(tzinfo=None)
    await db.seed(
        _model(id=1, name="live", meta={"max_model_len": 262144}),
        _model(id=2, name="removed", meta={"max_model_len": 4096}),
        _route(id=1, created_model_id=None, meta={"max_model_len": 4096}),
        _target(id=1, route_id=1, model_id=1),
        deleted_target,
    )

    await refresh_route_context_length(db, 1)
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 262144}


@pytest.mark.asyncio
async def test_backend_switch_strips_stale_context_keys_from_model_meta(
    db, monkeypatch
):
    """Switching a deployment's backend removes runtime context keys observed
    from the previous backend while preserving non-context metadata, and
    persists the cleaned dict through the session commit."""
    await db.seed(
        _model(
            id=1,
            name="qwen",
            backend=BackendEnum.ASCEND_MINDIE.value,
            meta={"max_total_tokens": 8192, "max_input_length": 4096, "keep": "yes"},
        )
    )
    model = await Model.one_by_id(db, 1)
    monkeypatch.setattr(
        models_module, "_assert_model_update_name_available", AsyncMock()
    )
    monkeypatch.setattr(models_module, "assert_cluster_belongs_to_org", AsyncMock())
    monkeypatch.setattr(
        models_module, "_merge_scaling_schedule_update", lambda *a, **k: None
    )
    monkeypatch.setattr(models_module, "validate_model_in", AsyncMock())
    monkeypatch.setattr(
        models_module, "apply_scaling_schedule_baseline", lambda *a, **k: None
    )
    monkeypatch.setattr(models_module, "validate_shared_kv_cache", AsyncMock())
    monkeypatch.setattr(
        models_module, "assert_model_routes_accept_contract", AsyncMock()
    )
    monkeypatch.setattr(
        models_module.ModelRoute, "one_by_fields", AsyncMock(return_value=None)
    )
    await models_module._apply_model_update(
        db,
        MagicMock(),
        model,
        ModelUpdate(
            name="qwen",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            replicas=1,
            backend=BackendEnum.VLLM.value,
        ),
    )
    await db.commit()
    db.expunge_all()

    persisted = await Model.one_by_id(db, 1)
    assert persisted.backend == BackendEnum.VLLM.value
    assert persisted.meta == {"keep": "yes"}


@pytest.mark.asyncio
async def test_auto_created_route_replaced_with_provider_keeps_route_context_key(db):
    """When a model-created route no longer has any live deployment targets
    (e.g. replaced with a provider target), ``sync_categories_and_meta`` must
    keep the route's context keys instead of copying the creator model's."""
    gone_target = _target(id=1, route_id=1, model_id=1)
    gone_target.deleted_at = datetime.now(timezone.utc).replace(tzinfo=None)
    await db.seed(
        _model(id=1, name="creator", meta={"max_model_len": 262144}),
        _provider(id=2),
        _route(
            id=1,
            created_model_id=1,
            categories=["llm"],
            meta={"max_model_len": 128000},
        ),
        gone_target,
        _target(id=2, route_id=1, model_id=None, provider_id=2),
    )

    creator = await Model.one_by_id(db, 1)
    synced = await sync_categories_and_meta(
        db, creator, Event(type=EventType.UPDATED, data=creator)
    )

    assert synced == {1}
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 128000}


@pytest.mark.asyncio
async def test_sync_target_routes_context_length_skips_excluded_routes(db):
    """Routes already handled by ``sync_categories_and_meta`` are excluded from
    ``sync_target_routes_context_length`` to avoid redundant queries."""
    await db.seed(
        _model(id=1, meta={"max_model_len": 262144}),
        _route(id=1, name="auto", created_model_id=1, meta={"max_model_len": 1048576}),
        _route(
            id=2, name="manual", created_model_id=None, meta={"max_model_len": 1048576}
        ),
        _target(id=1, route_id=1, model_id=1),
        _target(id=2, route_id=2, model_id=1),
    )

    with patch(
        "gpustack.server.route_context_length.refresh_route_context_length",
        wraps=refresh_route_context_length,
    ) as spy:
        await sync_target_routes_context_length(db, model_id=1, exclude_route_ids={1})

    spy.assert_awaited_once_with(db, 2)
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 1048576}
    assert (await ModelRoute.one_by_id(db, 2)).meta == {"max_model_len": 262144}


@pytest.mark.asyncio
async def test_save_pd_worker_metadata_replaces_stale_backend_context_keys(db):
    """PD worker metadata merges replace stale context keys from a previous
    backend while preserving unrelated metadata."""
    model = _model(
        id=1,
        name="pd-qwen",
        meta={"n_ctx": 8192, "n_slot": 2, "keep": "yes"},
    )
    model.cluster_id = 1
    model.pd_revision_state = PDRevisionState(
        saved_revision_id=1,
        target_revision_id=1,
        running_revision_id=1,
        execution_id="exec-1",
    )
    instance = ModelInstance(
        id=10,
        name="pd-qwen-1",
        model_id=1,
        model_name="pd-qwen",
        worker_id=7,
        source=SourceEnum.HUGGING_FACE,
        pd_revision_id=1,
    )
    await db.seed(model, instance)

    attached = await Model.one_by_id(db, 1)
    worker_user = SimpleNamespace(worker=SimpleNamespace(id=7, cluster_id=1))
    update = ModelUpdate(
        name="pd-qwen",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org/repo",
        meta={"max_model_len": 262144},
    )

    result = await models_module._save_pd_worker_metadata(
        db, worker_user, attached, update
    )

    assert result.meta == {"keep": "yes", "max_model_len": 262144}


@pytest.mark.asyncio
async def test_pd_role_backend_override_uses_serving_role_backend(db):
    """When PD serving roles override ``model.backend`` (e.g. vLLM roles under
    a MindIE parent), context length is extracted using the serving roles'
    effective backend."""
    model = _model(
        id=1,
        name="pd-override",
        backend=BackendEnum.ASCEND_MINDIE.value,
        meta={"max_model_len": 131072},
    )
    model.roles = [
        RoleSpec(name="router", backend="MindIE-Motor"),
        RoleSpec(name="prefill", backend=BackendEnum.VLLM.value),
        RoleSpec(name="decode", backend=BackendEnum.VLLM.value),
    ]
    await db.seed(
        model,
        _route(id=1, created_model_id=None, meta={"max_model_len": 1048576}),
        _target(id=1, route_id=1, model_id=1),
    )

    await refresh_route_context_length(db, 1)
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 131072}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed_fields, changes_unknown, should_sync",
    [
        ({"ready_replicas": ([0], [1])}, False, False),
        ({"description": (["a"], ["b"])}, False, False),
        ({"meta": ([{}], [{"max_model_len": 262144}])}, False, True),
        ({"backend": (["MindIE"], ["vLLM"])}, False, True),
        ({"roles": ([], [])}, False, True),
        ({}, False, True),
        ({"ready_replicas": ([0], [1])}, True, True),
    ],
)
async def test_sync_target_routes_context_length_gates_on_changed_fields(
    db, changed_fields, changes_unknown, should_sync
):
    await db.seed(
        _model(id=1, meta={"max_model_len": 262144}),
        _route(id=1, created_model_id=None, meta={"max_model_len": 1048576}),
        _target(id=1, route_id=1, model_id=1),
    )
    model = await Model.one_by_id(db, 1)
    event = Event(
        type=EventType.UPDATED,
        data=model,
        changed_fields=changed_fields,
        changes_unknown=changes_unknown,
    )

    await sync_target_routes_context_length(db, model_id=1, event=event)

    expected = 262144 if should_sync else 1048576
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": expected}


@pytest.mark.asyncio
async def test_heterogeneous_pd_deployment_merges_additively_and_derives_minimum(db):
    """A custom PD deployment mixing distinct serving backends (vLLM prefill +
    MindIE decode) merges peer observations additively without oscillating,
    and route derivation takes the minimum across each serving backend."""
    model = _model(
        id=1,
        name="pd-mixed",
        backend=BackendEnum.VLLM.value,
        meta={},
    )
    model.cluster_id = 1
    model.roles = [
        RoleSpec(name="prefill", backend=BackendEnum.VLLM.value),
        RoleSpec(name="decode", backend=BackendEnum.ASCEND_MINDIE.value),
    ]
    model.pd_revision_state = PDRevisionState(
        saved_revision_id=1,
        target_revision_id=1,
        running_revision_id=1,
        execution_id="exec-1",
    )
    instance = ModelInstance(
        id=10,
        name="pd-mixed-1",
        model_id=1,
        model_name="pd-mixed",
        worker_id=7,
        source=SourceEnum.HUGGING_FACE,
        pd_revision_id=1,
    )
    await db.seed(
        model,
        instance,
        _route(id=1, created_model_id=None, meta={"max_model_len": 1048576}),
        _target(id=1, route_id=1, model_id=1),
    )

    worker_user = SimpleNamespace(worker=SimpleNamespace(id=7, cluster_id=1))
    attached = await Model.one_by_id(db, 1)
    await models_module._save_pd_worker_metadata(
        db,
        worker_user,
        attached,
        ModelUpdate(
            name="pd-mixed",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            meta={"max_model_len": 32768},
        ),
    )
    attached = await Model.one_by_id(db, 1)
    await models_module._save_pd_worker_metadata(
        db,
        worker_user,
        attached,
        ModelUpdate(
            name="pd-mixed",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            meta={"max_total_tokens": 8192, "max_input_length": 4096},
        ),
    )
    # Re-reporting from prefill must keep decode's keys and settle without churning.
    attached = await Model.one_by_id(db, 1)
    settled = await models_module._save_pd_worker_metadata(
        db,
        worker_user,
        attached,
        ModelUpdate(
            name="pd-mixed",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="org/repo",
            meta={"max_model_len": 32768},
        ),
    )
    assert settled.meta == {
        "max_model_len": 32768,
        "max_total_tokens": 8192,
        "max_input_length": 4096,
    }

    await refresh_route_context_length(db, 1)
    assert (await ModelRoute.one_by_id(db, 1)).meta == {"max_model_len": 8192}
