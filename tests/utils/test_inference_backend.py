"""Read-time backend merges preserve ORM state and shared catalog semantics."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.utils.inference_backend import merge_backend_definitions


def test_merging_session_rows_does_not_share_the_owner_orm_state():
    platform = InferenceBackend(
        backend_name='router-custom', default_run_command='router', enabled=True
    )
    owner = InferenceBackend(
        id=7,
        backend_name='router-custom',
        owner_principal_id=42,
        default_run_command=None,
    )
    with Session() as session:
        session.add(owner)
        state = inspect(owner)
        history = state.attrs.default_run_command.history
        merged = merge_backend_definitions(platform, owner)
        assert inspect(merged) is not state
        assert inspect(merged).session is None
        assert inspect(merged).transient
        assert merged.default_run_command == 'router'
        assert owner.default_run_command is None
        assert state.attrs.default_run_command.history == history


@pytest.mark.parametrize(
    'platform_enabled,owner_enabled,expected',
    [
        (True, False, True),
        (False, True, True),
        (False, False, False),
        (True, None, True),
    ],
)
def test_catalog_enabled_is_the_union_of_platform_and_org(
    platform_enabled, owner_enabled, expected
):
    platform = InferenceBackend(backend_name='router-custom', enabled=platform_enabled)
    owner = InferenceBackend(
        backend_name='router-custom',
        owner_principal_id=42,
        enabled=owner_enabled,
        version_configs=VersionConfigDict(root={}),
    )
    assert merge_backend_definitions(platform, owner).enabled is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, False], ids=["cached", "fresh"])
async def test_model_backend_resolution_distinguishes_model_and_platform_scope(
    monkeypatch, cached
):
    from gpustack.schemas.models import BackendEnum, Model, RoleSpec, get_backend_family
    from gpustack.utils.inference_backend import (
        load_model_backend_families,
        resolve_backend_family_name,
    )

    definitions = {
        None: InferenceBackend(backend_name="vendor", backend_family=BackendEnum.VLLM),
        42: InferenceBackend(
            backend_name="vendor",
            backend_family=BackendEnum.SGLANG,
            owner_principal_id=42,
        ),
    }
    catalog = AsyncMock(return_value=list(definitions.values()))
    lookup = AsyncMock(
        side_effect=lambda _session, fields: definitions[fields["owner_principal_id"]]
    )
    monkeypatch.setattr(InferenceBackend, "cached_all", catalog)
    monkeypatch.setattr(InferenceBackend, "one_by_fields", lookup)
    model = Model(
        name="m1",
        source="local_path",
        local_path="/model",
        backend="vendor",
        owner_principal_id=42,
        roles=[
            RoleSpec(name="prefill", backend="vendor"),
            RoleSpec(name="router", backend="vendor-router"),
        ],
    )
    session = AsyncMock()

    families = await load_model_backend_families(session, model, cached=cached)
    assert get_backend_family(model, families) == BackendEnum.SGLANG
    assert (
        await resolve_backend_family_name(session, "vendor", None, cached=cached)
        == BackendEnum.VLLM
    )
    assert get_backend_family(model, {}) == "vendor"
    assert model.backend == "vendor"
    assert model.owner_principal_id == 42

    if cached:
        assert catalog.await_count == 2
        lookup.assert_not_awaited()
    else:
        catalog.assert_not_awaited()
        assert lookup.await_args_list == [
            call(session, {"backend_name": "vendor", "owner_principal_id": owner})
            for owner in (None, 42, None)
        ]


def test_independent_worker_model_reads_resolve_a_family_per_definition():
    from gpustack.client.generated_model_client import ModelClient
    from gpustack.schemas.models import BackendEnum, get_backend, get_backend_family
    from gpustack.utils.inference_backend import backend_family_from_definition

    http_client = Mock()
    response = http_client.get_httpx_client.return_value.get.return_value
    response.status_code = 200
    response.json.return_value = {
        'id': 5,
        'name': 'model',
        'source': 'local_path',
        'local_path': '/model',
        'backend': 'nightly',
        'backend_version': 'nightly-20261126',
        'owner_principal_id': 42,
        'created_at': '2026-11-26T12:00:00Z',
        'updated_at': '2026-11-26T12:00:00Z',
    }
    models = ModelClient(http_client)
    backend_lookup = Mock(
        side_effect=[
            SimpleNamespace(backend_name='nightly', backend_family=BackendEnum.VLLM),
            SimpleNamespace(backend_name='nightly', backend_family=BackendEnum.SGLANG),
            InferenceBackend(backend_name='nightly'),
        ]
    )

    for expected in (BackendEnum.VLLM, BackendEnum.SGLANG, 'nightly'):
        model = models.get(5, use_cache=False)
        assert get_backend_family(model, {}) == 'nightly'
        backend = backend_lookup(get_backend(model), model.owner_principal_id)

        assert backend_lookup.call_args.args == ('nightly', 42)
        assert backend_family_from_definition(get_backend(model), backend) == expected
        assert model.backend == 'nightly'
        assert model.backend_version == 'nightly-20261126'

        assert get_backend_family(model, {}) == 'nightly'
