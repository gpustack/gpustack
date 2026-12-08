from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter, ValidationError
from sqlmodel import select

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    NotFoundException,
)
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes import models as routes
from gpustack.schemas.clusters import ClusterProvider
from gpustack.schemas.models import GPUSelector, Model, RoleSpec, SourceEnum
from gpustack.schemas.model_revisions import ModelRevision
from gpustack.server.db import get_session
from tests.routes.test_docker_gpu_slice_routes import host
from tests.routes.test_model_pause import deployment, schedule, set_time
from tests.scheduler import test_docker_gpu_admission as admission

sessions = admission.sessions


def context(org=5):
    return TenantContext(
        user=SimpleNamespace(id=None, kind='user'),
        is_platform_admin=False,
        current_principal_id=org,
        org_role=None,
        accessible_cluster_ids=set(),
    )


def action(**values):
    return TypeAdapter(routes.ModelLifecycleAction).validate_python(values)


@pytest.fixture
def boundary(monkeypatch):
    session = MagicMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    patches = []

    async def update(model, patch, **kwargs):
        patches.append(patch)
        for key, value in patch.items():
            setattr(model, key, value)

    monkeypatch.setattr(
        routes, 'ModelService', lambda session: SimpleNamespace(update=update)
    )
    monkeypatch.setattr(routes, 'assert_cluster_belongs_to_org', AsyncMock())
    monkeypatch.setattr(routes, 'validate_shared_kv_cache', AsyncMock())
    monkeypatch.setattr(routes, 'revoke_model_access_cache', AsyncMock())
    monkeypatch.setattr('gpustack.envs.TIMEZONE', 'UTC')
    monkeypatch.setattr(routes, 'ensure_baseline', AsyncMock(return_value=object()))
    monkeypatch.setattr(routes, 'record_update', AsyncMock())
    return session, patches


def found(session, model):
    row = MagicMock()
    row.one_or_none.return_value = model
    session.exec = AsyncMock(return_value=row)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'source,source_fields',
    [
        (SourceEnum.LOCAL_PATH, {'local_path': '/models/weighted'}),
        (SourceEnum.HUGGING_FACE, {'huggingface_repo_id': 'org/model'}),
        (SourceEnum.MODEL_SCOPE, {'model_scope_model_id': 'org/model'}),
    ],
)
async def test_model_lifecycle_uses_locked_identity_and_only_writes_replica_target(
    boundary, source, source_fields
):
    session, patches = boundary
    model = deployment(
        source=source, replicas=1, env={'CURRENT_RUNTIME': 'current'}, **source_fields
    )
    found(session, model)
    result = await routes.update_model_lifecycle(
        session, context(), model.id, action(action='scale', replicas=3)
    )
    assert result.replicas == 3
    assert patches == [{'replicas': 3}]
    assert model.env == {'CURRENT_RUNTIME': 'current'}
    assert model.distributed_inference_across_workers is False
    assert session.exec.call_args.args[0]._for_update_arg is not None
    assert session.exec.call_args.args[0].get_execution_options()['populate_existing']


@pytest.mark.asyncio
async def test_role_scaling_merges_only_named_counts_and_preserves_disabled_parent(
    boundary,
):
    session, patches = boundary
    model = deployment(
        replicas=0,
        roles=[
            RoleSpec(
                name='prefill', replicas=1, backend_parameters=['--max-model-len=4096']
            ),
            RoleSpec(name='decode', replicas=3),
        ],
    )
    found(session, model)
    await routes.update_model_lifecycle(
        session,
        context(),
        model.id,
        action(action='scale_roles', replicas_by_role={'prefill': 2}),
    )
    assert list(patches[0]) == ['roles']
    assert [role.replicas for role in model.roles] == [2, 3]
    assert model.roles[0].backend_parameters == ['--max-model-len=4096']
    assert model.replicas == 0
    with pytest.raises(ConflictException):
        await routes.update_model_lifecycle(
            session,
            context(),
            model.id,
            action(action='scale_roles', replicas_by_role={'removed': 2}),
        )


@pytest.mark.asyncio
async def test_lifecycle_reads_current_schedule_and_guards_tenant_and_delete(
    boundary, monkeypatch
):
    session, patches = boundary
    set_time(monkeypatch, 9)
    model = deployment(replicas=4, scaling_schedule=schedule(replicas=4))
    found(session, model)
    await routes.update_model_lifecycle(
        session, context(), model.id, action(action='stop')
    )
    assert model.replicas == 0 and model.scaling_schedule.paused
    assert set(patches[-1]) == {'replicas', 'scaling_schedule'}
    assert (
        await routes.update_model_lifecycle(
            session, context(), model.id, action(action='stop')
        )
        is None
    )
    await routes.update_model_lifecycle(
        session, context(), model.id, action(action='start')
    )
    assert model.replicas == 4 and not model.scaling_schedule.paused
    with pytest.raises(ConflictException):
        await routes.update_model_lifecycle(
            session, context(), model.id, action(action='scale', replicas=7)
        )
    await routes.update_model_lifecycle(
        session,
        context(),
        model.id,
        action(action='scale', replicas=7, disable_schedule=True),
    )
    assert model.replicas == 7 and not model.scaling_schedule.enabled
    assert model.scaling_schedule.rules[0].replicas == 4
    with pytest.raises(NotFoundException):
        await routes.update_model_lifecycle(
            session, context(org=6), model.id, action(action='stop')
        )
    model.deleted_at = datetime.now(timezone.utc)
    with pytest.raises(ConflictException):
        await routes.update_model_lifecycle(
            session, context(), model.id, action(action='stop')
        )
    assert len(patches) == 3


def test_lifecycle_body_cannot_contain_a_model_snapshot():
    with pytest.raises(ValidationError):
        action(action='scale', replicas=2, gpu_selector={'gpu_ids': ['old:cuda:0']})
    with pytest.raises(ValidationError):
        action(action='scale_roles', replicas_by_role={'prefill': 0})


@pytest.mark.asyncio
async def test_http_lifecycle_accepts_operation_body_and_returns_public_model(boundary):
    session, patches = boundary
    model = deployment(replicas=0)
    found(session, model)
    app = FastAPI()
    app.include_router(routes.router, prefix='/models')
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = context
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url='http://test'
    ) as client:
        url = f'/models/{model.id}/lifecycle'
        response = await client.patch(url, json={'action': 'start'})
        assert response.status_code == 200
        assert response.json()['replicas'] == 1
        assert (await client.patch(url, json={'action': 'start'})).json() is None
        response = await client.patch(
            url, json={'action': 'stop', 'gpu_selector': None}
        )
        assert response.status_code == 422
    assert patches == [{'replicas': 1}]


@pytest.mark.asyncio
async def test_start_requires_a_physical_identity_for_an_unbound_draft(
    boundary, monkeypatch
):
    session, patches = boundary
    worker = host()
    card = worker.status.gpu_devices[0]
    model = deployment(
        backend='vLLM',
        cluster_id=1,
        replicas=0,
        gpu_selector=GPUSelector(
            gpu_ids=['docker:cuda:0'],
            docker_slice={'memory_percent': 25, 'compute_percent': 50},
        ),
    )
    found(session, model)
    monkeypatch.setattr(
        routes.Cluster,
        'one_by_id',
        AsyncMock(return_value=SimpleNamespace(provider=ClusterProvider.Docker)),
    )
    monkeypatch.setattr(
        routes.WorkerService, 'get_by_cluster_id_name', AsyncMock(return_value=worker)
    )
    card.docker_slice_supported = False
    with pytest.raises(BadRequestException):
        await routes.update_model_lifecycle(
            session, context(), model.id, action(action='start')
        )
    assert model.replicas == 0 and not patches
    card.docker_slice_supported = True
    with pytest.raises(BadRequestException):
        await routes.update_model_lifecycle(
            session, context(), model.id, action(action='start')
        )
    assert model.replicas == 0 and not patches
    model.gpu_selector.docker_slice.gpu_uuid = card.uuid
    await routes.update_model_lifecycle(
        session, context(), model.id, action(action='start')
    )
    assert model.replicas == 1
    assert model.gpu_selector.docker_slice.gpu_uuid == card.uuid
    assert set(patches[0]) == {'replicas'}


@pytest.mark.asyncio
async def test_scale_refreshes_stale_model_and_preserves_new_slice_uuid(
    sessions, monkeypatch
):
    worker, (model,), _ = await admission._seed_competing_models(sessions, ((25, 50),))
    target_gpu = worker.status.gpu_devices[0].uuid
    # The model cache is unrelated to database locking and configuration history.
    monkeypatch.setattr(routes, 'revoke_model_access_cache', AsyncMock())
    async with sessions() as editor, sessions() as scaler:
        stale = await Model.one_by_id(scaler, model.id)
        current = await Model.one_by_id(editor, model.id, for_update=True)
        latest = GPUSelector(
            gpu_ids=current.gpu_selector.gpu_ids,
            docker_slice={
                'gpu_uuid': target_gpu,
                'memory_percent': 40,
                'compute_percent': 25,
            },
        )
        await current.update(editor, {'gpu_selector': latest}, auto_commit=False)
        await editor.commit()
        result = await routes.update_model_lifecycle(
            scaler,
            context(model.owner_principal_id),
            model.id,
            action(action='scale', replicas=2),
        )
        assert result is stale
        assert result.replicas == 2
        assert result.gpu_selector == latest
        revisions = (
            await scaler.exec(
                select(ModelRevision).where(ModelRevision.model_id == model.id)
            )
        ).all()
        assert [
            row.spec['replicas']
            for row in sorted(revisions, key=lambda row: row.revision)
        ] == [1, 2]
