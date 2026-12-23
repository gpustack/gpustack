"""Runtime cross-tenant isolation matrix for tenant-owned CRUD resource routes.

Mounts the real ``v1_base_router`` and drives an authenticated Org B owner
against resources owned by Org A, verifying that:
- ``GET /{id}`` denies cross-tenant reads (404) without leaking Org A fields.
- ``PUT /{id}`` denies cross-tenant updates (403/404) without mutating rows.
- ``DELETE /{id}`` denies cross-tenant deletes (403/404) without deleting rows.
- ``GET`` list queries always attach a tenant filter scoping to Org B's
  principal (never issuing an unfiltered scan).
- ``GET ?watch=true`` streams never replay or forward Org A rows to Org B.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, FrozenSet, Sequence, Tuple
from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
import httpx
import pytest
from sqlalchemy.dialects import postgresql

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.mixins import active_record
from gpustack.routes import (
    api_keys,
    benchmarks,
    cache_services,
    cloud_credentials,
    clusters,
    custom_recipes,
    gpu_instance_persistent_volume_types,
    gpu_instance_persistent_volumes,
    gpu_instance_ssh_public_keys,
    gpu_instance_templates,
    gpu_instances,
    inference_backend,
    model_files,
    model_instances,
    model_provider,
    model_routes,
    models,
    worker_pools,
    workers,
)
from gpustack.routes.routes import v1_base_router
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.benchmark import Benchmark
from gpustack.schemas.cache_services import CacheService, CacheServiceConfig
from gpustack.schemas.clusters import (
    CloudCredential,
    Cluster,
    ClusterProvider,
    WorkerPool,
)
from gpustack.schemas.common import PaginatedList, Pagination
from gpustack.schemas.custom_recipes import CustomRecipe
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
)
from gpustack.schemas.gpu_instance_ssh_public_keys import GPUInstanceSSHPublicKey
from gpustack.schemas.gpu_instance_templates import GPUInstanceTemplate
from gpustack.schemas.gpu_instances import GPUInstance, GPUInstanceSpec
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.model_files import ModelFile
from gpustack.schemas.model_provider import (
    ModelProvider,
    ModelProviderTypeEnum,
    OpenAIConfig,
)
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.models import Model, ModelInstance, SourceEnum
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.workers import Worker
from gpustack.server.bus import Event, EventType
from gpustack.server.db import get_session

ORG_A_ID = 101
ORG_B_ID = 202
ORG_A_CLUSTER_ID = 11
ORG_B_CLUSTER_ID = 22
ORG_A_USER_ID = 1001
ORG_A_MEMBER_USER_ID = 1002
ORG_B_USER_ID = 2002
PERSONAL_USER_ID = 3003
ORG_A_MARKER = "org-a-confidential-resource"
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _org_b_user() -> SimpleNamespace:
    return SimpleNamespace(
        id=ORG_B_USER_ID,
        username="org-b-owner",
        name="org-b-owner",
        kind=PrincipalType.USER,
        is_admin=False,
        is_active=True,
        worker=None,
    )


def _org_b_context() -> TenantContext:
    return TenantContext(
        user=_org_b_user(),
        is_platform_admin=False,
        current_principal_id=ORG_B_ID,
        org_role=OrgRole.OWNER,
        accessible_cluster_ids={ORG_B_CLUSTER_ID},
        accessible_cluster_owner_ids={ORG_B_ID},
    )


def _org_a_member_context() -> TenantContext:
    member = SimpleNamespace(
        id=ORG_A_MEMBER_USER_ID,
        username="org-a-member",
        name="org-a-member",
        kind=PrincipalType.USER,
        is_admin=False,
        is_active=True,
        worker=None,
    )
    return TenantContext(
        user=member,
        is_platform_admin=False,
        current_principal_id=ORG_A_ID,
        org_role=OrgRole.MEMBER,
        accessible_cluster_ids={ORG_A_CLUSTER_ID},
        accessible_cluster_owner_ids={ORG_A_ID},
    )


def _personal_scope_context() -> TenantContext:
    user = SimpleNamespace(
        id=PERSONAL_USER_ID,
        username="personal-user",
        name="personal-user",
        kind=PrincipalType.USER,
        is_admin=False,
        is_active=True,
        worker=None,
    )
    return TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=PERSONAL_USER_ID,
        org_role=None,
        current_is_personal_scope=True,
        accessible_cluster_ids=set(),
        accessible_cluster_owner_ids=set(),
    )


@dataclass(frozen=True)
class TenantResourceSpec:
    table_name: str
    prefix: str
    model: type
    route_module: Any
    build_org_a_row: Callable[[], Any]
    update_payload: Dict[str, Any]
    has_get_by_id: bool = True
    supports_watch: bool = True
    item_query_suffix: str = ""
    expected_list_marker: str = str(ORG_B_ID)
    enforces_global_write_guard: bool = True


def _make_cluster() -> Cluster:
    return Cluster(
        id=1,
        name=ORG_A_MARKER,
        provider=ClusterProvider.Docker,
        owner_principal_id=ORG_A_ID,
        registration_token="org-a-reg-token",
        created_at=NOW,
        updated_at=NOW,
    )


def _make_cloud_credential() -> CloudCredential:
    return CloudCredential(
        id=1,
        name=ORG_A_MARKER,
        provider=ClusterProvider.DigitalOcean,
        key="org-a-key",
        secret="org-a-secret",
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_worker_pool() -> WorkerPool:
    return WorkerPool(
        id=1,
        name=ORG_A_MARKER,
        cluster_id=ORG_A_CLUSTER_ID,
        instance_type="g4dn.xlarge",
        os_image="ubuntu-22.04",
        image_name="gpustack/worker:latest",
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_worker() -> Worker:
    return Worker(
        id=1,
        name=ORG_A_MARKER,
        hostname="org-a-worker.local",
        ip="10.0.0.10",
        ifname="eth0",
        port=10150,
        cluster_id=ORG_A_CLUSTER_ID,
        token="org-a-worker-token",
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_model() -> Model:
    return Model(
        id=1,
        name=ORG_A_MARKER,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org-a/private-model",
        cluster_id=ORG_A_CLUSTER_ID,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_model_instance() -> ModelInstance:
    return ModelInstance(
        id=1,
        name=ORG_A_MARKER,
        model_id=1,
        model_name=ORG_A_MARKER,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org-a/private-model",
        cluster_id=ORG_A_CLUSTER_ID,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_model_file() -> ModelFile:
    return ModelFile(
        id=1,
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="org-a/private-model",
        worker_id=1,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_model_provider() -> ModelProvider:
    return ModelProvider(
        id=1,
        name=ORG_A_MARKER,
        config=OpenAIConfig(type=ModelProviderTypeEnum.OPENAI),
        api_tokens=["sk-org-a-secret"],
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_model_route() -> ModelRoute:
    return ModelRoute(
        id=1,
        name=ORG_A_MARKER,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_cache_service() -> CacheService:
    return CacheService(
        id=1,
        name=ORG_A_MARKER,
        provider_name="LMCache",
        cluster_id=ORG_A_CLUSTER_ID,
        config=CacheServiceConfig(),
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_benchmark() -> Benchmark:
    return Benchmark(
        id=1,
        name=ORG_A_MARKER,
        model_id=1,
        model_name=ORG_A_MARKER,
        model_instance_name=ORG_A_MARKER,
        cluster_id=ORG_A_CLUSTER_ID,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_custom_recipe() -> CustomRecipe:
    return CustomRecipe(
        id=1,
        name=ORG_A_MARKER,
        owner_principal_id=ORG_A_ID,
        recipe={"title": ORG_A_MARKER, "variants": []},
        revision=1,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_api_key() -> ApiKey:
    return ApiKey(
        id=1,
        name=ORG_A_MARKER,
        access_key="gpustack_org_a_key",
        hashed_secret_key="hashed-org-a-secret",
        user_id=ORG_A_USER_ID,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_inference_backend() -> InferenceBackend:
    return InferenceBackend(
        id=1,
        backend_name=ORG_A_MARKER,
        is_built_in=False,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_gpu_instance() -> GPUInstance:
    return GPUInstance(
        id=1,
        name=ORG_A_MARKER,
        cluster_id=ORG_A_CLUSTER_ID,
        spec=GPUInstanceSpec(type_="gpu", image="busybox"),
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_gpu_pv() -> GPUInstancePersistentVolume:
    return GPUInstancePersistentVolume(
        id=1,
        name=ORG_A_MARKER,
        cluster_id=ORG_A_CLUSTER_ID,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_gpu_pv_type() -> GPUInstancePersistentVolumeType:
    return GPUInstancePersistentVolumeType(
        id=1,
        name=ORG_A_MARKER,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_gpu_ssh_key() -> GPUInstanceSSHPublicKey:
    return GPUInstanceSSHPublicKey(
        id=1,
        name=ORG_A_MARKER,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


def _make_gpu_template() -> GPUInstanceTemplate:
    return GPUInstanceTemplate(
        id=1,
        name=ORG_A_MARKER,
        owner_principal_id=ORG_A_ID,
        created_at=NOW,
        updated_at=NOW,
    )


TENANT_RESOURCE_SPECS: Tuple[TenantResourceSpec, ...] = (
    TenantResourceSpec(
        table_name="clusters",
        prefix="/clusters",
        model=Cluster,
        route_module=clusters,
        build_org_a_row=_make_cluster,
        update_payload={"name": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="cloud_credentials",
        prefix="/cloud-credentials",
        model=CloudCredential,
        route_module=cloud_credentials,
        build_org_a_row=_make_cloud_credential,
        update_payload={"name": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="worker_pools",
        prefix="/worker-pools",
        model=WorkerPool,
        route_module=worker_pools,
        build_org_a_row=_make_worker_pool,
        update_payload={"name": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="workers",
        prefix="/workers",
        model=Worker,
        route_module=workers,
        build_org_a_row=_make_worker,
        update_payload={"name": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="models",
        prefix="/models",
        model=Model,
        route_module=models,
        build_org_a_row=_make_model,
        update_payload={
            "name": "hijacked",
            "source": "huggingface",
            "huggingface_repo_id": "org-b/model",
        },
        enforces_global_write_guard=False,
    ),
    TenantResourceSpec(
        table_name="model_instances",
        prefix="/model-instances",
        model=ModelInstance,
        route_module=model_instances,
        build_org_a_row=_make_model_instance,
        update_payload={
            "name": "hijacked",
            "model_name": "hijacked",
            "source": "huggingface",
            "huggingface_repo_id": "org-b/model",
        },
        enforces_global_write_guard=False,
    ),
    TenantResourceSpec(
        table_name="model_files",
        prefix="/model-files",
        model=ModelFile,
        route_module=model_files,
        build_org_a_row=_make_model_file,
        update_payload={
            "source": "huggingface",
            "huggingface_repo_id": "org-b/model",
        },
    ),
    TenantResourceSpec(
        table_name="model_providers",
        prefix="/model-providers",
        model=ModelProvider,
        route_module=model_provider,
        build_org_a_row=_make_model_provider,
        update_payload={"name": "hijacked", "config": {"type": "openai"}},
        enforces_global_write_guard=False,
    ),
    TenantResourceSpec(
        table_name="model_routes",
        prefix="/model-routes",
        model=ModelRoute,
        route_module=model_routes,
        build_org_a_row=_make_model_route,
        update_payload={"name": "hijacked"},
        enforces_global_write_guard=False,
    ),
    TenantResourceSpec(
        table_name="cache_services",
        prefix="/cache-services",
        model=CacheService,
        route_module=cache_services,
        build_org_a_row=_make_cache_service,
        update_payload={
            "name": "hijacked",
            "provider_name": "LMCache",
            "cluster_id": ORG_B_CLUSTER_ID,
        },
        enforces_global_write_guard=False,
    ),
    TenantResourceSpec(
        table_name="benchmarks",
        prefix="/benchmarks",
        model=Benchmark,
        route_module=benchmarks,
        build_org_a_row=_make_benchmark,
        update_payload={"name": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="custom_recipes",
        prefix="/custom-recipes",
        model=CustomRecipe,
        route_module=custom_recipes,
        build_org_a_row=_make_custom_recipe,
        update_payload={"name": ORG_A_MARKER, "title": "hijacked", "variants": []},
        supports_watch=False,
        item_query_suffix="?revision=1",
    ),
    TenantResourceSpec(
        table_name="api_keys",
        prefix="/api-keys",
        model=ApiKey,
        route_module=api_keys,
        build_org_a_row=_make_api_key,
        update_payload={"name": "hijacked"},
        has_get_by_id=False,
    ),
    TenantResourceSpec(
        table_name="inference_backends",
        prefix="/inference-backends",
        model=InferenceBackend,
        route_module=inference_backend,
        build_org_a_row=_make_inference_backend,
        update_payload={"backend_name": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="gpu_instances",
        prefix="/gpu-instances",
        model=GPUInstance,
        route_module=gpu_instances,
        build_org_a_row=_make_gpu_instance,
        update_payload={"description": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="gpu_instance_persistent_volumes",
        prefix="/gpu-instance-persistent-volumes",
        model=GPUInstancePersistentVolume,
        route_module=gpu_instance_persistent_volumes,
        build_org_a_row=_make_gpu_pv,
        update_payload={"description": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="gpu_instance_persistent_volume_types",
        prefix="/gpu-instance-persistent-volume-types",
        model=GPUInstancePersistentVolumeType,
        route_module=gpu_instance_persistent_volume_types,
        build_org_a_row=_make_gpu_pv_type,
        update_payload={"description": "hijacked"},
    ),
    TenantResourceSpec(
        table_name="gpu_instance_ssh_public_keys",
        prefix="/gpu-instance-ssh-public-keys",
        model=GPUInstanceSSHPublicKey,
        route_module=gpu_instance_ssh_public_keys,
        build_org_a_row=_make_gpu_ssh_key,
        update_payload={"spec": {"data": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA"}},
    ),
    TenantResourceSpec(
        table_name="gpu_instance_templates",
        prefix="/gpu-instance-templates",
        model=GPUInstanceTemplate,
        route_module=gpu_instance_templates,
        build_org_a_row=_make_gpu_template,
        update_payload={"spec": {"image": "busybox"}},
    ),
)

RUNTIME_ISOLATION_COVERED_TABLES: FrozenSet[str] = frozenset(
    spec.table_name for spec in TENANT_RESOURCE_SPECS
)

# Workload-level GPU Service tables where OrgRole.MEMBER intentionally passes
# assert_org_owned_writable(..., allow_member=True) for rows owned by their own
# organization (global rows and other organizations' rows stay denied).
MEMBER_WRITABLE_ORG_TABLES: FrozenSet[str] = frozenset(
    {
        "gpu_instances",
        "gpu_instance_persistent_volumes",
        "gpu_instance_ssh_public_keys",
        "gpu_instance_templates",
    }
)

# Nullable-owner tables whose PUT/DELETE handlers currently rely on
# assert_resource_visible instead of checking writability on owner_principal_id=None.
# Tracked via strict xfail so enabling writability checks immediately promotes them.
_NULLABLE_GLOBAL_WRITE_XFAIL_TABLES: FrozenSet[str] = frozenset(
    {
        "model_files",
        "benchmarks",
    }
)


def _spec_has_nullable_owner(spec: TenantResourceSpec) -> bool:
    return bool(spec.model.__table__.columns["owner_principal_id"].nullable)


def _global_write_guard_params():
    params = []
    for spec in TENANT_RESOURCE_SPECS:
        if not (_spec_has_nullable_owner(spec) or spec.enforces_global_write_guard):
            continue
        for method in ("PUT", "DELETE"):
            marks = []
            if spec.table_name in _NULLABLE_GLOBAL_WRITE_XFAIL_TABLES:
                marks.append(
                    pytest.mark.xfail(
                        strict=True,
                        reason=(
                            "Handler checks assert_resource_visible instead of "
                            "writability on nullable owner_principal_id=None rows"
                        ),
                    )
                )
            params.append(
                pytest.param(
                    spec,
                    method,
                    id=f"{spec.table_name}-{method.lower()}",
                    marks=marks,
                )
            )
    return params


def _compile_clause(clause: Any) -> str:
    return str(
        clause.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )


@pytest.fixture(scope="module")
def shared_app() -> FastAPI:
    app = FastAPI()
    register_handlers(app)
    app.include_router(v1_base_router, prefix="/v2")
    return app


def _configure_app(app: FastAPI, ctx: TenantContext, session: Any) -> FastAPI:
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_tenant_context] = lambda: ctx
    app.dependency_overrides[get_current_user] = lambda: ctx.user
    return app


@pytest.fixture(autouse=True)
def _reset_overrides(shared_app: FastAPI):
    yield
    shared_app.dependency_overrides.clear()


def _make_mock_session(row: Any) -> MagicMock:
    result = MagicMock()
    result.first.return_value = row
    result.one_or_none.return_value = row
    result.all.return_value = [row]
    result.scalars.return_value.all.return_value = [row]

    session = MagicMock()
    session.info = {}
    session.exec = AsyncMock(return_value=result)
    session.execute = AsyncMock(return_value=result)
    session.get = AsyncMock(return_value=row)
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.flush = AsyncMock()
    return session


def _patch_org_a_lookup(monkeypatch, spec: TenantResourceSpec, row: Any, session: Any):
    """Stub single-row reads to expose Org A's row unless filtered by query fields."""
    lookup_hits: list[str] = []

    async def fake_one_by_id(*args, **kwargs):
        lookup_hits.append("one_by_id")
        return row

    async def fake_one_by_fields(*args, **kwargs):
        lookup_hits.append("one_by_fields")
        fields = kwargs.get("fields")
        if fields is None and len(args) >= 2:
            fields = args[1]
        fields = fields or {}
        if (
            "owner_principal_id" in fields
            and fields["owner_principal_id"] != row.owner_principal_id
        ):
            return None
        return row

    orig_exec = session.exec

    async def tracked_exec(*args, **kwargs):
        lookup_hits.append("session.exec")
        return await orig_exec(*args, **kwargs)

    session.exec = tracked_exec

    monkeypatch.setattr(spec.model, "one_by_id", fake_one_by_id)
    monkeypatch.setattr(spec.model, "one_by_fields", fake_one_by_fields)

    if spec.model is Worker:
        worker_svc = MagicMock()

        async def fake_worker_get_by_id(*args, **kwargs):
            lookup_hits.append("WorkerService.get_by_id")
            return row

        worker_svc.get_by_id = fake_worker_get_by_id
        monkeypatch.setattr(workers, "WorkerService", lambda *a, **kw: worker_svc)

    if hasattr(spec.route_module, "async_session"):

        @asynccontextmanager
        async def _fake_async_session():
            yield session

        monkeypatch.setattr(spec.route_module, "async_session", _fake_async_session)

    update_spy = AsyncMock(side_effect=AssertionError("Cross-tenant update executed"))
    delete_spy = AsyncMock(side_effect=AssertionError("Cross-tenant delete executed"))
    save_spy = AsyncMock(side_effect=AssertionError("Cross-tenant save executed"))
    monkeypatch.setattr(spec.model, "update", update_spy)
    monkeypatch.setattr(spec.model, "delete", delete_spy)
    monkeypatch.setattr(spec.model, "save", save_spy)
    return lookup_hits, update_spy, delete_spy, save_spy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec",
    [s for s in TENANT_RESOURCE_SPECS if s.has_get_by_id],
    ids=lambda s: s.table_name,
)
async def test_cross_tenant_get_by_id_returns_404(monkeypatch, shared_app, spec):
    row = spec.build_org_a_row()
    session = _make_mock_session(row)
    lookup_hits, _, _, _ = _patch_org_a_lookup(monkeypatch, spec, row, session)
    app = _configure_app(shared_app, _org_b_context(), session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        response = await client.get(f"/v2{spec.prefix}/1")

    assert lookup_hits, f"GET {spec.prefix}/1 did not reach resource lookup"
    assert (
        response.status_code == 404
    ), f"{spec.prefix}/1 returned {response.status_code}: {response.text}"
    assert response.json().get("code") == 404
    assert ORG_A_MARKER not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", TENANT_RESOURCE_SPECS, ids=lambda s: s.table_name)
async def test_cross_tenant_update_is_denied_without_mutation(
    monkeypatch, shared_app, spec
):
    row = spec.build_org_a_row()
    session = _make_mock_session(row)
    lookup_hits, update_spy, delete_spy, save_spy = _patch_org_a_lookup(
        monkeypatch, spec, row, session
    )
    app = _configure_app(shared_app, _org_b_context(), session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        response = await client.put(
            f"/v2{spec.prefix}/1{spec.item_query_suffix}",
            json=spec.update_payload,
        )

    assert lookup_hits, f"PUT {spec.prefix}/1 did not reach resource lookup"
    assert response.status_code in (
        403,
        404,
    ), f"PUT {spec.prefix}/1 returned {response.status_code}: {response.text}"
    assert response.json().get("code") in (403, 404)
    assert ORG_A_MARKER not in response.text
    update_spy.assert_not_awaited()
    delete_spy.assert_not_awaited()
    save_spy.assert_not_awaited()
    session.commit.assert_not_awaited()
    session.flush.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", TENANT_RESOURCE_SPECS, ids=lambda s: s.table_name)
async def test_cross_tenant_delete_is_denied_without_mutation(
    monkeypatch, shared_app, spec
):
    row = spec.build_org_a_row()
    session = _make_mock_session(row)
    lookup_hits, update_spy, delete_spy, save_spy = _patch_org_a_lookup(
        monkeypatch, spec, row, session
    )
    app = _configure_app(shared_app, _org_b_context(), session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        response = await client.delete(f"/v2{spec.prefix}/1{spec.item_query_suffix}")

    assert lookup_hits, f"DELETE {spec.prefix}/1 did not reach resource lookup"
    assert response.status_code in (
        403,
        404,
    ), f"DELETE {spec.prefix}/1 returned {response.status_code}: {response.text}"
    assert response.json().get("code") in (403, 404)
    assert ORG_A_MARKER not in response.text
    update_spy.assert_not_awaited()
    delete_spy.assert_not_awaited()
    save_spy.assert_not_awaited()
    session.commit.assert_not_awaited()
    session.flush.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", TENANT_RESOURCE_SPECS, ids=lambda s: s.table_name)
async def test_list_endpoint_scopes_query_to_caller_tenant(
    monkeypatch, shared_app, spec
):
    captured: list[Tuple[Dict[str, Any], Sequence[Any]]] = []
    empty_page = PaginatedList(
        items=[],
        pagination=Pagination(page=1, perPage=100, total=0, totalPage=0),
    )

    async def fake_paginated_by_query(*args, **kwargs):
        fields = kwargs.get("fields")
        if fields is None and len(args) >= 2:
            fields = args[1]
        extra = kwargs.get("extra_conditions")
        captured.append((dict(fields or {}), list(extra or [])))
        return empty_page

    async def fake_all_by_fields(*args, **kwargs):
        fields = kwargs.get("fields")
        if fields is None and len(args) >= 2:
            fields = args[1]
        extra = kwargs.get("extra_conditions")
        captured.append((dict(fields or {}), list(extra or [])))
        return []

    monkeypatch.setattr(spec.model, "paginated_by_query", fake_paginated_by_query)
    monkeypatch.setattr(spec.model, "all_by_fields", fake_all_by_fields)

    session = _make_mock_session(None)
    session.exec.return_value.all.return_value = []
    session.exec.return_value.scalars.return_value.all.return_value = []
    if hasattr(spec.route_module, "async_session"):

        @asynccontextmanager
        async def _fake_async_session():
            yield session

        monkeypatch.setattr(spec.route_module, "async_session", _fake_async_session)

    app = _configure_app(shared_app, _org_b_context(), session)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        response = await client.get(f"/v2{spec.prefix}")

    assert (
        response.status_code == 200
    ), f"GET {spec.prefix} returned {response.status_code}: {response.text}"
    assert (
        captured
    ), f"GET {spec.prefix} did not invoke a query on {spec.model.__name__}"

    fields, conditions = captured[0]
    compiled = " AND ".join(_compile_clause(cond) for cond in conditions)
    has_owner_field = fields.get("owner_principal_id") == ORG_B_ID
    has_owner_clause = (
        "owner_principal_id" in compiled and spec.expected_list_marker in compiled
    )
    assert has_owner_field or has_owner_clause, (
        f"GET {spec.prefix} did not scope {spec.model.__name__} to Org B "
        f"({ORG_B_ID}); fields={fields!r}, extra_conditions={compiled!r}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec",
    [s for s in TENANT_RESOURCE_SPECS if s.supports_watch],
    ids=lambda s: s.table_name,
)
async def test_watch_stream_never_leaks_other_org_rows(monkeypatch, shared_app, spec):
    org_a_row = spec.build_org_a_row()
    cached_all = AsyncMock(return_value=[org_a_row])
    monkeypatch.setattr(spec.model, "cached_all", cached_all)

    events = [
        Event(type=EventType.CREATED, data=org_a_row, id=org_a_row.id),
        Event(type=EventType.UPDATED, data=org_a_row, id=org_a_row.id),
        Event(type=EventType.DELETED, data=org_a_row, id=org_a_row.id),
        Event(type=EventType.HEARTBEAT, data=None),
    ]
    subscriber = SimpleNamespace(
        receive=AsyncMock(side_effect=[*events, StopAsyncIteration()])
    )
    bus = MagicMock()
    bus.subscribe.return_value = subscriber
    monkeypatch.setattr(active_record, "event_bus", bus)

    session = _make_mock_session(None)
    session.exec.return_value.all.return_value = []
    session.exec.return_value.scalars.return_value.all.return_value = []
    if hasattr(spec.route_module, "async_session"):

        @asynccontextmanager
        async def _fake_async_session():
            yield session

        monkeypatch.setattr(spec.route_module, "async_session", _fake_async_session)

    app = _configure_app(shared_app, _org_b_context(), session)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        async with client.stream("GET", f"/v2{spec.prefix}?watch=true") as resp:
            assert resp.status_code == 200
            raw = (await resp.aread()).decode()

    cached_all.assert_awaited_once()
    assert subscriber.receive.await_count == len(events) + 1
    bus.subscribe.assert_called_once()
    bus.unsubscribe.assert_called_once()
    assert (
        raw == "\n\n"
    ), f"GET {spec.prefix}?watch=true emitted unexpected watch output: {raw!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefix,model,payload",
    [
        (
            "/clusters",
            Cluster,
            {"name": "spoofed", "provider": "Docker", "owner_principal_id": ORG_A_ID},
        ),
        (
            "/cloud-credentials",
            CloudCredential,
            {
                "name": "spoofed",
                "provider": "DigitalOcean",
                "key": "k",
                "secret": "s",
                "owner_principal_id": ORG_A_ID,
            },
        ),
        (
            "/inference-backends",
            InferenceBackend,
            {"backend_name": "spoofed-backend", "owner_principal_id": ORG_A_ID},
        ),
        (
            "/gpu-instances",
            GPUInstance,
            {
                "name": "spoofed",
                "cluster_id": ORG_B_CLUSTER_ID,
                "spec": {"type_": "gpu", "image": "busybox"},
                "owner_principal_id": ORG_A_ID,
            },
        ),
        (
            "/gpu-instance-persistent-volumes",
            GPUInstancePersistentVolume,
            {
                "name": "spoofed",
                "cluster_id": ORG_B_CLUSTER_ID,
                "spec": {"type": "s3", "access_modes": ["ReadWriteOnce"]},
                "owner_principal_id": ORG_A_ID,
            },
        ),
        (
            "/gpu-instance-persistent-volume-types",
            GPUInstancePersistentVolumeType,
            {
                "name": "spoofed",
                "spec": {"type": "hostPath"},
                "owner_principal_id": ORG_A_ID,
            },
        ),
        (
            "/gpu-instance-ssh-public-keys",
            GPUInstanceSSHPublicKey,
            {
                "name": "spoofed",
                "spec": {"data": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA"},
                "owner_principal_id": ORG_A_ID,
            },
        ),
        (
            "/gpu-instance-templates",
            GPUInstanceTemplate,
            {
                "name": "spoofed",
                "spec": {"image": "busybox"},
                "owner_principal_id": ORG_A_ID,
            },
        ),
    ],
    ids=[
        "clusters",
        "cloud_credentials",
        "inference_backends",
        "gpu_instances",
        "gpu_instance_persistent_volumes",
        "gpu_instance_persistent_volume_types",
        "gpu_instance_ssh_public_keys",
        "gpu_instance_templates",
    ],
)
async def test_cross_tenant_create_rejects_spoofed_owner_principal_id(
    monkeypatch, shared_app, prefix, model, payload
):
    """Org B cannot plant a new row into Org A by supplying owner_principal_id."""
    create_spy = AsyncMock(
        side_effect=AssertionError("Cross-tenant create should not execute")
    )
    monkeypatch.setattr(model, "create", create_spy)
    monkeypatch.setattr(model, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(model, "all_by_fields", AsyncMock(return_value=[]))

    session = _make_mock_session(None)
    session.exec.return_value.first.return_value = None
    session.exec.return_value.one_or_none.return_value = None
    session.exec.return_value.all.return_value = []
    app = _configure_app(shared_app, _org_b_context(), session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        response = await client.post(f"/v2{prefix}", json=payload)

    assert response.status_code in (400, 403, 422), (
        f"POST {prefix} with spoofed owner_principal_id returned "
        f"{response.status_code}: {response.text}"
    )
    assert (
        "owner_principal_id" in response.text
    ), f"POST {prefix} rejected for non-ownership reason: {response.text}"
    create_spy.assert_not_awaited()
    session.commit.assert_not_awaited()
    session.flush.assert_not_awaited()


def test_member_writable_and_nullable_global_table_sets_are_valid():
    assert MEMBER_WRITABLE_ORG_TABLES <= RUNTIME_ISOLATION_COVERED_TABLES
    nullable_tables = {
        s.table_name for s in TENANT_RESOURCE_SPECS if _spec_has_nullable_owner(s)
    }
    assert _NULLABLE_GLOBAL_WRITE_XFAIL_TABLES <= nullable_tables


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["PUT", "DELETE"])
@pytest.mark.parametrize(
    "spec",
    [
        s
        for s in TENANT_RESOURCE_SPECS
        if s.table_name not in MEMBER_WRITABLE_ORG_TABLES
    ],
    ids=lambda s: s.table_name,
)
async def test_same_org_member_cannot_mutate_owner_only_resources(
    monkeypatch, shared_app, spec, method
):
    """A plain OrgRole.MEMBER cannot update or delete owner-only rows in their own org."""
    row = spec.build_org_a_row()
    session = _make_mock_session(row)
    lookup_hits, update_spy, delete_spy, save_spy = _patch_org_a_lookup(
        monkeypatch, spec, row, session
    )
    app = _configure_app(shared_app, _org_a_member_context(), session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        url = f"/v2{spec.prefix}/1{spec.item_query_suffix}"
        if method == "PUT":
            response = await client.put(url, json=spec.update_payload)
        else:
            response = await client.delete(url)

    assert lookup_hits or "Insufficient organization role" in response.text, (
        f"Same-org member {method} {spec.prefix}/1 neither reached resource lookup "
        f"nor failed role dependency: {response.status_code} {response.text}"
    )
    assert response.status_code in (403, 404), (
        f"Same-org member {method} {spec.prefix}/1 returned "
        f"{response.status_code}: {response.text}"
    )
    assert response.json().get("code") in (403, 404)
    assert ORG_A_MARKER not in response.text
    update_spy.assert_not_awaited()
    delete_spy.assert_not_awaited()
    save_spy.assert_not_awaited()
    session.commit.assert_not_awaited()
    session.flush.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["PUT", "DELETE"])
@pytest.mark.parametrize("spec", TENANT_RESOURCE_SPECS, ids=lambda s: s.table_name)
async def test_personal_scope_cannot_mutate_org_resources(
    monkeypatch, shared_app, spec, method
):
    """A personal-scope caller (org_role=None) cannot update or delete org-owned rows."""
    row = spec.build_org_a_row()
    session = _make_mock_session(row)
    lookup_hits, update_spy, delete_spy, save_spy = _patch_org_a_lookup(
        monkeypatch, spec, row, session
    )
    app = _configure_app(shared_app, _personal_scope_context(), session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        url = f"/v2{spec.prefix}/1{spec.item_query_suffix}"
        if method == "PUT":
            response = await client.put(url, json=spec.update_payload)
        else:
            response = await client.delete(url)

    assert lookup_hits or "Insufficient organization role" in response.text, (
        f"Personal-scope {method} {spec.prefix}/1 neither reached resource lookup "
        f"nor failed role dependency: {response.status_code} {response.text}"
    )
    assert response.status_code in (403, 404), (
        f"Personal-scope {method} {spec.prefix}/1 returned "
        f"{response.status_code}: {response.text}"
    )
    assert response.json().get("code") in (403, 404)
    assert ORG_A_MARKER not in response.text
    update_spy.assert_not_awaited()
    delete_spy.assert_not_awaited()
    save_spy.assert_not_awaited()
    session.commit.assert_not_awaited()
    session.flush.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_kind", ["org_member", "personal_scope"])
@pytest.mark.parametrize(
    "prefix,model,payload",
    [
        ("/clusters", Cluster, {"name": "member-cluster", "provider": "Docker"}),
        (
            "/clusters/1/worker-pools",
            WorkerPool,
            {
                "name": "member-pool",
                "instance_type": "g4dn.xlarge",
                "os_image": "ubuntu-22.04",
                "image_name": "gpustack/worker:latest",
            },
        ),
        (
            "/cloud-credentials",
            CloudCredential,
            {
                "name": "member-cred",
                "provider": "DigitalOcean",
                "key": "k",
                "secret": "s",
            },
        ),
        (
            "/models",
            Model,
            {
                "name": "member-model",
                "source": "huggingface",
                "huggingface_repo_id": "org-a/model",
                "cluster_id": ORG_A_CLUSTER_ID,
            },
        ),
        (
            "/model-providers",
            ModelProvider,
            {"name": "member-provider", "config": {"type": "openai"}},
        ),
        ("/model-routes", ModelRoute, {"name": "member-route"}),
        (
            "/cache-services",
            CacheService,
            {
                "name": "member-cache",
                "provider_name": "LMCache",
                "cluster_id": ORG_A_CLUSTER_ID,
            },
        ),
        (
            "/benchmarks",
            Benchmark,
            {"name": "member-bench", "model_id": 1, "model_instance_name": "inst-1"},
        ),
        (
            "/custom-recipes",
            CustomRecipe,
            {"name": "member-recipe", "title": "t", "variants": []},
        ),
        (
            "/inference-backends",
            InferenceBackend,
            {"backend_name": "member-backend"},
        ),
        (
            "/gpu-instance-persistent-volume-types",
            GPUInstancePersistentVolumeType,
            {"name": "member-pv-type", "spec": {"type": "hostPath"}},
        ),
    ],
    ids=[
        "clusters",
        "worker_pools",
        "cloud_credentials",
        "models",
        "model_providers",
        "model_routes",
        "cache_services",
        "benchmarks",
        "custom_recipes",
        "inference_backends",
        "gpu_instance_persistent_volume_types",
    ],
)
async def test_same_org_member_and_personal_scope_cannot_create_owner_only_resources(
    monkeypatch, shared_app, caller_kind, prefix, model, payload
):
    """Org members and personal-scope callers cannot create org-owner-only resources."""
    create_spy = AsyncMock(
        side_effect=AssertionError("Underprivileged create should not execute")
    )
    monkeypatch.setattr(model, "create", create_spy)
    monkeypatch.setattr(model, "one_by_fields", AsyncMock(return_value=None))
    monkeypatch.setattr(model, "all_by_fields", AsyncMock(return_value=[]))

    session = _make_mock_session(None)
    session.exec.return_value.first.return_value = None
    session.exec.return_value.one_or_none.return_value = None
    session.exec.return_value.all.return_value = []
    if prefix == "/clusters/1/worker-pools":
        monkeypatch.setattr(
            Cluster, "one_by_id", AsyncMock(return_value=_make_cluster())
        )
    ctx = (
        _org_a_member_context()
        if caller_kind == "org_member"
        else _personal_scope_context()
    )
    request_payload = dict(payload)
    if prefix == "/inference-backends":
        request_payload["owner_principal_id"] = ctx.current_principal_id
    app = _configure_app(shared_app, ctx, session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        response = await client.post(f"/v2{prefix}", json=request_payload)

    assert response.status_code in (403, 422), (
        f"{caller_kind} POST {prefix} returned "
        f"{response.status_code}: {response.text}"
    )
    assert (
        "Insufficient organization role" in response.text
        or "does not belong to the current organization" in response.text
    ), f"{caller_kind} POST {prefix} rejected for non-authz reason: {response.text}"
    create_spy.assert_not_awaited()
    session.commit.assert_not_awaited()
    session.flush.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("spec,method", _global_write_guard_params())
async def test_non_admin_org_owner_cannot_mutate_global_rows(
    monkeypatch, shared_app, spec, method
):
    """Non-admin Org owners cannot update or delete Global (owner_principal_id=None) rows."""
    row = spec.build_org_a_row()
    row.owner_principal_id = None
    if hasattr(row, "cluster_id"):
        row.cluster_id = ORG_B_CLUSTER_ID
    session = _make_mock_session(row)
    lookup_hits, update_spy, delete_spy, save_spy = _patch_org_a_lookup(
        monkeypatch, spec, row, session
    )
    app = _configure_app(shared_app, _org_b_context(), session)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://server"
    ) as client:
        url = f"/v2{spec.prefix}/1{spec.item_query_suffix}"
        if method == "PUT":
            response = await client.put(url, json=spec.update_payload)
        else:
            response = await client.delete(url)

    assert lookup_hits, f"{method} {spec.prefix}/1 did not reach resource lookup"
    assert response.status_code in (403, 404), (
        f"Global-row {method} {spec.prefix}/1 returned "
        f"{response.status_code}: {response.text}"
    )
    assert response.json().get("code") in (403, 404)
    assert ORG_A_MARKER not in response.text
    update_spy.assert_not_awaited()
    delete_spy.assert_not_awaited()
    save_spy.assert_not_awaited()
    session.commit.assert_not_awaited()
    session.flush.assert_not_awaited()
