"""Model renames preserve per-Org name uniqueness at the API boundary."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from gpustack.api.exceptions import AlreadyExistsException
from gpustack.api.tenant import TenantContext
from gpustack.routes import models as routes
from gpustack.schemas.models import Model, ModelUpdate, RoleSpec, SourceEnum


def model(**values):
    return Model(
        **{
            'id': 1,
            'name': 'original',
            'source': SourceEnum.HUGGING_FACE,
            'created_at': datetime(2026, 11, 29, tzinfo=timezone.utc),
            'updated_at': datetime(2026, 11, 29, tzinfo=timezone.utc),
            'huggingface_repo_id': 'org/model',
            'owner_principal_id': 5,
            'cluster_id': 1,
            'backend': 'vllm',
            'distributed_inference_across_workers': False,
            **values,
        }
    )


def update(stored, **values):
    return ModelUpdate.model_validate({**stored.model_dump(), **values})


@pytest.fixture
def boundary(monkeypatch):
    session = MagicMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    service = SimpleNamespace(update=AsyncMock())
    name_lookup = AsyncMock(return_value=None)

    monkeypatch.setattr(routes, 'ModelService', lambda session: service)
    monkeypatch.setattr(routes.Model, 'one_by_fields', name_lookup)
    monkeypatch.setattr(routes, 'assert_cluster_belongs_to_org', AsyncMock())
    monkeypatch.setattr(routes, 'validate_model_in', AsyncMock())
    monkeypatch.setattr(routes, 'validate_shared_kv_cache', AsyncMock())
    monkeypatch.setattr(routes, 'assert_model_routes_accept_contract', AsyncMock())
    monkeypatch.setattr(
        routes.ModelRoute, 'one_by_fields', AsyncMock(return_value=None)
    )
    monkeypatch.setattr(routes, 'revoke_model_access_cache', AsyncMock())
    monkeypatch.setattr(routes, 'ensure_baseline', AsyncMock(return_value=None))
    ctx = TenantContext(
        user=SimpleNamespace(id=99, kind='user'),
        is_platform_admin=False,
        current_principal_id=5,
        org_role=None,
        accessible_cluster_ids=set(),
    )
    return session, ctx, service, name_lookup


@pytest.mark.asyncio
async def test_update_canonicalizes_changed_role_backends(boundary):
    session, ctx, service, _ = boundary
    stored = model(
        roles=[
            RoleSpec(name='decode', backend='vllm'),
            RoleSpec(name='prefill', backend='vendor-vllm'),
        ]
    )
    incoming = update(
        stored,
        roles=[
            RoleSpec(name='decode', backend='vllm'),
            RoleSpec(name='prefill', backend='vllm'),
            RoleSpec(name='router', backend='sglang'),
        ],
    )

    await routes._apply_model_update(session, ctx, stored, incoming)

    saved = service.update.await_args.args[1]
    assert [role.backend for role in saved.roles] == [
        'vllm',
        'vLLM',
        'SGLang',
    ]


@pytest.mark.asyncio
async def test_rename_to_taken_name_returns_conflict_without_update(boundary):
    session, ctx, service, name_lookup = boundary
    stored = model()
    name_lookup.return_value = model(id=2, name='taken')
    incoming = update(stored, name='taken')

    with pytest.raises(AlreadyExistsException) as error:
        await routes._apply_model_update(session, ctx, stored, incoming)

    assert error.value.status_code == 409
    assert error.value.message == "Model with name 'taken' already exists."
    service.update.assert_not_awaited()

    with pytest.raises(AlreadyExistsException) as saved_error:
        await routes.save_model_update(session, ctx, stored, incoming)

    assert saved_error.value.status_code == 409
    assert saved_error.value.message == "Model with name 'taken' already exists."
    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()
    service.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'name, found, looked_up',
    [
        ('available', None, True),
        ('original', None, False),
        # A lookup that answers with the model itself is not a collision.
        ('renamed', 'self', True),
    ],
    ids=['free-name', 'unchanged-name', 'same-row'],
)
async def test_rename_without_collision_updates_model(boundary, name, found, looked_up):
    session, ctx, service, name_lookup = boundary
    stored = model()
    name_lookup.return_value = stored if found == 'self' else found

    await routes._apply_model_update(session, ctx, stored, update(stored, name=name))

    assert name_lookup.await_count == (1 if looked_up else 0)
    service.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_rename_lookup_is_scoped_to_stored_model_org(boundary):
    session, ctx, service, name_lookup = boundary
    stored = model(owner_principal_id=17)

    await routes._apply_model_update(
        session, ctx, stored, update(stored, name='renamed')
    )

    assert name_lookup.await_args == call(
        session, {'name': 'renamed', 'owner_principal_id': 17}
    )
    service.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_with_taken_name_still_returns_conflict(monkeypatch):
    session = MagicMock()
    monkeypatch.setattr(
        routes.Model, 'one_by_fields', AsyncMock(return_value=model(name='taken'))
    )

    with pytest.raises(AlreadyExistsException) as error:
        await routes._assert_model_name_available(
            session, SimpleNamespace(name='taken'), 5
        )

    assert error.value.status_code == 409
    assert error.value.message == "Model with name 'taken' already exists."


@pytest.mark.asyncio
async def test_sparse_update_without_name_skips_name_lookup(boundary):
    session, ctx, service, name_lookup = boundary
    stored = model()
    incoming = ModelUpdate.model_construct(description='edited')

    await routes._apply_model_update(session, ctx, stored, incoming)

    name_lookup.assert_not_awaited()
    service.update.assert_awaited_once()
