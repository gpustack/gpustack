"""Model file acquisition for catalog CPU Routers of every family."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.schemas.models import Model, ModelInstance, ModelInstanceStateEnum
from gpustack.server import controllers
from gpustack.utils import pd_router_launch
from tests.utils.model import new_model, new_model_instance


def _router():
    instance = new_model_instance(
        1, 'router', 2, worker_id=1, state=ModelInstanceStateEnum.INITIALIZING
    )
    instance.cluster_id = 1
    instance.role = 'router'
    instance.pd_revision_id = 1
    instance.resolved_path = '/models/old'
    return instance


def _patch(monkeypatch, instance, needs, features):
    service = SimpleNamespace(update=AsyncMock())
    acquire = AsyncMock(return_value=[])
    monkeypatch.setattr(ModelInstance, 'one_by_id', AsyncMock(return_value=instance))
    monkeypatch.setattr(
        Model,
        'one_by_id',
        AsyncMock(return_value=new_model(2, 'm', huggingface_repo_id='o/r')),
    )
    monkeypatch.setattr(
        controllers.Worker,
        'one_by_id',
        AsyncMock(
            return_value=SimpleNamespace(
                status=SimpleNamespace(pd_execution_features=features)
            )
        ),
    )
    monkeypatch.setattr(
        controllers, 'load_pd_execution_model', AsyncMock(return_value=object())
    )
    monkeypatch.setattr(
        pd_router_launch, 'standalone_router_model_files', lambda *args: needs
    )
    monkeypatch.setattr(controllers, 'ModelInstanceService', lambda session: service)
    monkeypatch.setattr(controllers, 'get_or_create_model_files_for_instance', acquire)
    monkeypatch.setattr(
        controllers,
        'get_or_create_lora_model_files_for_instance',
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        controllers,
        '_get_worker_tenant_scopes',
        AsyncMock(return_value={1: (1, None)}),
    )
    monkeypatch.setattr(controllers, 'sync_instance_files_state', AsyncMock())
    return service, acquire


@pytest.mark.asyncio
async def test_router_reading_no_model_file_starts_without_acquisition(monkeypatch):
    instance = _router()
    service, acquire = _patch(monkeypatch, instance, 'none', [])

    await controllers.ensure_instance_model_file(MagicMock(), instance)

    assert instance.state == ModelInstanceStateEnum.STARTING
    assert instance.resolved_path is None
    service.update.assert_awaited_once_with(instance)
    acquire.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('supported', [True, False])
async def test_router_reading_a_tokenizer_never_acquires_weights_when_supported(
    monkeypatch, supported
):
    instance = _router()
    session = MagicMock(commit=AsyncMock())
    _, acquire = _patch(
        monkeypatch,
        instance,
        'tokenizer',
        ['sglang_tokenizer_only'] if supported else [],
    )

    await controllers.ensure_instance_model_file(session, instance)

    if supported:
        acquire.assert_awaited_once_with(session, instance, tokenizer_only=True)
    else:
        acquire.assert_any_await(session, instance)


@pytest.mark.asyncio
async def test_engine_image_router_keeps_full_acquisition(monkeypatch):
    instance = _router()
    session = MagicMock(commit=AsyncMock())
    _, acquire = _patch(monkeypatch, instance, None, ['sglang_tokenizer_only'])

    await controllers.ensure_instance_model_file(session, instance)

    acquire.assert_any_await(session, instance)
    assert all('tokenizer_only' not in call.kwargs for call in acquire.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('role', 'needs', 'local_path'),
    [
        ('kv-conductor', None, False),
        ('router', 'none', False),
        ('router', 'tokenizer', True),
    ],
)
@pytest.mark.parametrize('scopes', [{1: (2, None)}, {}])
async def test_pd_direct_start_roles_reject_cross_cluster_or_missing_worker(
    monkeypatch, role, needs, local_path, scopes
):
    from gpustack.schemas.models import SourceEnum

    instance = _router()
    instance.role = role
    if local_path:
        instance.source = SourceEnum.LOCAL_PATH
        instance.local_path = '/models/local'
    service, acquire = _patch(
        monkeypatch,
        instance,
        needs,
        ['sglang_tokenizer_only'] if needs == 'tokenizer' else [],
    )
    monkeypatch.setattr(
        controllers,
        '_get_worker_tenant_scopes',
        AsyncMock(return_value=scopes),
    )

    await controllers.ensure_instance_model_file(MagicMock(), instance)

    assert instance.state == ModelInstanceStateEnum.INITIALIZING
    service.update.assert_not_awaited()
    acquire.assert_not_awaited()
