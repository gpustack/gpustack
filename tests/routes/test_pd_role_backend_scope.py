"""Model create and update validate Router configuration in the owning Org."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from gpustack.api.exceptions import register_handlers
from gpustack.routes import models
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import BackendEnum, Model, RoleSpec, DisaggregationSpec
from gpustack.schemas.principals import PrincipalType
from gpustack.server.deps import get_session, get_tenant_context


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['create', 'update'])
@pytest.mark.parametrize('independent_engines', [False, True])
@pytest.mark.parametrize(
    'valid_org_command, cpu, error',
    [
        pytest.param(True, None, None, id='valid'),
        pytest.param(False, None, 'ORG_UNDECLARED', id='invalid-command'),
        pytest.param(True, 'inf', 'CPU request must be finite', id='infinite-cpu'),
        pytest.param(True, 'nan', 'CPU request must be finite', id='nan-cpu'),
    ],
)
async def test_pd_model_routes_validate_router_configuration(
    monkeypatch, operation, independent_engines, valid_org_command, cpu, error
):
    payload = {
        'name': 'pd',
        'cluster_id': 1,
        'source': 'local_path',
        'local_path': '/model',
        'backend': 'Custom',
        'image_name': 'parent:engine',
        'run_command': 'engine',
        'roles': [
            {'name': 'prefill'},
            {'name': 'decode'},
            {
                'name': 'router',
                'backend': 'Custom',
                'image_name': 'custom/router:1',
                'run_command': (
                    'router --port {{port}}'
                    if valid_org_command
                    else 'router {{ORG_UNDECLARED}}'
                ),
            },
        ],
        'disaggregation': {'mode': 'custom'},
        'enable_model_route': False,
    }
    engines = {}
    if independent_engines:
        payload.update(
            backend='org-prefill',
            image_name=None,
            run_command=None,
        )
        payload['roles'][1]['backend'] = 'org-decode'
        engines = {'org-prefill': BackendEnum.VLLM, 'org-decode': BackendEnum.SGLANG}
    stored = Model(
        id=7,
        owner_principal_id=42,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        **{
            k: v
            for k, v in payload.items()
            if k not in {'enable_model_route', 'roles', 'disaggregation'}
        },
        roles=[RoleSpec.model_validate(role) for role in payload['roles']],
        disaggregation=DisaggregationSpec.model_validate(payload['disaggregation']),
    )
    if cpu is not None:
        payload['roles'][-1]['resources'] = {'cpu': cpu}

    def lookup_definition(session, fields):
        name, owner_id = fields['backend_name'], fields['owner_principal_id']
        return InferenceBackend(
            backend_name=name,
            owner_principal_id=owner_id,
            backend_family=engines[name] if owner_id == 42 else None,
        )

    lookup = AsyncMock(side_effect=lookup_definition)
    monkeypatch.setattr(InferenceBackend, 'one_by_fields', lookup)
    session = MagicMock(commit=AsyncMock(), rollback=AsyncMock())
    ctx = SimpleNamespace(
        current_principal_id=42, user=SimpleNamespace(id=99, kind=PrincipalType.USER)
    )
    monkeypatch.setattr(
        models, '_resolve_target_org', AsyncMock(return_value=(42, None))
    )
    monkeypatch.setattr(models, 'assert_cluster_belongs_to_org', AsyncMock())
    monkeypatch.setattr(models, '_assert_model_name_available', AsyncMock())
    monkeypatch.setattr(models, 'validate_shared_kv_cache', AsyncMock())
    monkeypatch.setattr(models, 'revoke_model_access_cache', AsyncMock())
    persist = AsyncMock(return_value=stored)
    monkeypatch.setattr(models, '_persist_model_create', persist)
    monkeypatch.setattr(models, 'lock_model', AsyncMock(return_value=stored))
    revision = SimpleNamespace(plan=None)
    monkeypatch.setattr(models, 'ensure_baseline', AsyncMock(return_value=revision))
    monkeypatch.setattr(models, 'record_update', AsyncMock(return_value=revision))
    save = AsyncMock()
    monkeypatch.setattr(
        models, 'ModelService', lambda session: SimpleNamespace(update=save)
    )
    monkeypatch.setattr(
        models.ModelRoute, 'one_by_fields', AsyncMock(return_value=None)
    )
    app = FastAPI()
    app.include_router(models.router, prefix='/v2/models')
    register_handlers(app)
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url='http://test'
    ) as client:
        if operation == 'create':
            response = await client.post('/v2/models', json=payload)
        else:
            update = {
                'name': 'pd',
                'source': 'local_path',
                'local_path': '/model',
                'description': 'edited',
            }
            if cpu is not None:
                update['roles'] = payload['roles']
            response = await client.put('/v2/models/7', json=update)
    assert response.status_code == (400 if error else 200), response.text
    assert [call.args[1] for call in lookup.call_args_list] == [
        {'backend_name': backend, 'owner_principal_id': scope}
        for backend in engines
        for scope in (None, 42)
    ]
    if error is None:
        assert response.json()['owner_principal_id'] == 42
        assert response.json()['backend'] == payload['backend']
        (persist if operation == 'create' else save).assert_awaited_once()
        session.commit.assert_awaited_once()
    else:
        assert response.json()['reason'] == 'BadRequest'
        assert error in response.json()['message']
        assert 'PLATFORM_ONLY' not in response.text
        persist.assert_not_awaited()
        save.assert_not_awaited()
        session.commit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "replicas"), [("PUT", 0), ("PUT", 1), ("POST", 1)])
async def test_node_gather_validates_bound_launch(monkeypatch, method, replicas):
    from gpustack.scheduler import evaluator
    from gpustack.schemas.inference_backend import VersionConfigDict
    from gpustack.schemas.model_revisions import ModelRevision
    from gpustack.schemas.models import GatherSpec, PDRevisionState, SourceEnum
    from gpustack.schemas.pd_mode_resolution import PDDeploymentPlan, PDResolvedRole
    from gpustack.schemas.workers import Worker
    from gpustack.server.pd.mode_catalog import get_pd_mode
    from gpustack.server.model_revisions import deployment_spec
    from gpustack.topology.tree import NODE_LAYER

    payload = {
        "name": "pd",
        "source": "local_path",
        "local_path": "/model",
    }
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    stored = Model(
        **{**payload, "source": SourceEnum.LOCAL_PATH},
        id=7,
        cluster_id=1,
        owner_principal_id=42,
        created_at=now,
        updated_at=now,
        backend=BackendEnum.VLLM,
        disaggregation=DisaggregationSpec(mode="vllm-nixl"),
        gather=GatherSpec(layer=NODE_LAYER, strategy="MustGather"),
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
        env={"GPUSTACK_SKIP_MODEL_EVALUATION": "1"},
        distributed_inference_across_workers=True,
        pd_revision_state=PDRevisionState(
            running_revision_id=3, last_successful_revision_id=3, execution_id="running"
        ),
    )
    planned_tp, catalog_tp = ("2", "8") if method == "PUT" else ("8", "2")
    plan = PDDeploymentPlan(
        mode="vllm-nixl",
        topology="pd",
        router="vLLM Router",
        catalog_digest="catalog",
        mode_spec=get_pd_mode("vllm-nixl"),
        roles={
            role.name: PDResolvedRole(
                backend="vLLM",
                backend_version="0.31.0",
                command_source="backend_version",
                run_command="serve --tp={{TP}}",
                env={"TP": planned_tp},
            )
            for role in stored.roles
        },
    )
    revision = ModelRevision(
        id=3,
        model_id=7,
        revision=1,
        spec=deployment_spec(stored),
        plan=plan.model_dump(mode="json"),
    )
    resolver = AsyncMock(
        return_value=InferenceBackend(
            backend_name="vLLM",
            default_version="0.31.0",
            version_configs=VersionConfigDict(
                root={
                    "0.31.0": {
                        "image_name": "example/engine",
                        "run_command": f"serve --tp={catalog_tp}",
                    }
                }
            ),
        )
    )
    monkeypatch.setattr(evaluator, "load_backend_definition", resolver)
    workers = AsyncMock(
        return_value=[
            SimpleNamespace(
                status=SimpleNamespace(
                    gpu_devices=[SimpleNamespace(vendor="nvidia") for _ in range(2)]
                )
            )
        ]
    )
    monkeypatch.setattr(Worker, "all_by_field", workers)
    monkeypatch.setattr(models, "lock_model", AsyncMock(return_value=stored))
    monkeypatch.setattr(models, "ensure_baseline", AsyncMock(return_value=revision))
    monkeypatch.setattr(models, "record_update", AsyncMock(return_value=revision))
    monkeypatch.setattr(models, "assert_cluster_belongs_to_org", AsyncMock())
    monkeypatch.setattr(models, "assert_model_routes_accept_contract", AsyncMock())
    monkeypatch.setattr(
        models.ModelRoute, "one_by_fields", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(models, "validate_shared_kv_cache", AsyncMock())
    monkeypatch.setattr(models, "revoke_model_access_cache", AsyncMock())
    monkeypatch.setattr(
        models, "_resolve_target_org", AsyncMock(return_value=(42, None))
    )
    monkeypatch.setattr(models, "_assert_model_name_available", AsyncMock())
    monkeypatch.setattr(models, "prepare_pd_plan_probe", AsyncMock())
    monkeypatch.setattr(models, "confirm_pd_plan", AsyncMock(return_value=plan))
    persist = AsyncMock()
    monkeypatch.setattr(models, "_persist_model_create", persist)
    update = AsyncMock()
    monkeypatch.setattr(
        models, "ModelService", lambda _: SimpleNamespace(update=update)
    )
    session = SimpleNamespace(
        exec=AsyncMock(), commit=AsyncMock(), rollback=AsyncMock()
    )
    ctx = SimpleNamespace(
        current_principal_id=42, user=SimpleNamespace(id=99, kind=PrincipalType.USER)
    )
    app = FastAPI()
    app.include_router(models.router, prefix="/v2/models")
    register_handlers(app)
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        if method == "PUT":
            response = await client.put(
                "/v2/models/7", json={**payload, "replicas": replicas}
            )
        else:
            response = await client.post(
                "/v2/models",
                json={
                    **payload,
                    "cluster_id": stored.cluster_id,
                    "backend": stored.backend,
                    "roles": [role.model_dump(mode="json") for role in stored.roles],
                    "disaggregation": stored.disaggregation.model_dump(mode="json"),
                    "gather": stored.gather.model_dump(mode="json"),
                    "env": stored.env,
                    "enable_model_route": False,
                    "pd_plan_commit": {"preview_token": "confirmed"},
                },
            )
    assert response.status_code == (200 if method == "PUT" else 400), response.text
    workers.assert_awaited_once()
    resolver.assert_not_awaited()
    if method == "PUT":
        update.assert_awaited_once()
    else:
        assert "'prefill' needs 8 GPUs" in response.json()["message"]
        persist.assert_not_awaited()
