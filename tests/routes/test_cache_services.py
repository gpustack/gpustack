"""Cache-service route handler checks.

Handlers are driven directly with mocked tenant contexts and patched
ActiveRecord class methods, covering the create validation matrix, the
delete-protection scan over shared extended-KV-cache references, the
the user-facing immutability of identity
fields on update, and the instance-delete / log-proxy endpoints.
"""

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack_runner import list_runners

from gpustack.server.bus import Event, EventType
from gpustack.schemas.cache_providers import with_runner_versions
from gpustack.server.cache_provider_catalog import asset_providers
from gpustack.api.exceptions import (
    AlreadyExistsException,
    BadRequestException,
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.api.tenant import TenantContext
from gpustack.routes import cache_services as cache_services_route
from gpustack.schemas.cache_providers import (
    CacheProvider,
    CacheProviderField,
    CacheProviderIntegration,
    CacheProviderL2Backend,
    CacheProviderL2Field,
    CacheProviderVersionConfig,
)
from gpustack.schemas.cache_services import (
    CacheServiceConfig,
    CacheServiceCreate,
    CacheServiceL2Storage,
    CacheServiceStateEnum,
    CacheServiceUpdate,
)
from gpustack.worker.logs import LogOptions

from gpustack.schemas.models import ExtendedKVCacheConfig, KVCacheModeEnum, RoleSpec
from gpustack.schemas.principals import PrincipalType

ORG_PRINCIPAL = 42


@pytest.fixture(autouse=True)
def catalog_lookup(monkeypatch):
    """The catalog is a table, and these tests hand their code a mock session.
    Default to what this installation serves with no document configured — the
    packaged declarations with their release lines filled in, since a provider
    reading its versions off the runner images has none before that — and let a
    test install a declaration of its own over it."""
    served = with_runner_versions(asset_providers(), list_runners())

    async def lookup(_session, name=None):
        wanted = (name or "").lower()
        return next(
            (provider for provider in served if provider.name.lower() == wanted),
            None,
        )

    for target in ("gpustack.routes.cache_services.get_cache_provider",):
        monkeypatch.setattr(target, lookup)
    monkeypatch.setattr(
        cache_services_route, "fetch_worker_names", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        cache_services_route, "fetch_worker_identities", AsyncMock(return_value={})
    )


def _fake_lookup(provider):
    """Stand in for the catalog lookup, which reads a table: a coroutine taking
    the session its caller holds."""

    async def lookup(_session, name=None):
        if name is None or provider is None:
            return provider
        return provider if name.lower() == provider.name.lower() else None

    return lookup


def _user_ctx(principal_id: int = ORG_PRINCIPAL) -> TenantContext:
    user = MagicMock()
    user.kind = PrincipalType.USER
    return TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=principal_id,
        org_role=None,
    )


def _system_ctx() -> TenantContext:
    """A worker/cluster service account (kind=SYSTEM, full bypass)."""
    user = MagicMock()
    user.kind = PrincipalType.SYSTEM
    return TenantContext(
        user=user,
        is_platform_admin=False,
        current_principal_id=None,
        org_role=None,
    )


def _provider(
    topology="replicas",
    custom_version=False,
    management_url=False,
) -> CacheProvider:

    return CacheProvider(
        name="LMCache",
        topology=topology,
        default_version="v1",
        versions={"v1": CacheProviderVersionConfig(image="lmcache:v1")},
        custom_version=custom_version,
        management_url=management_url,
        inference_backend_integrations=[CacheProviderIntegration(backend="vLLM")],
        fields=[
            CacheProviderField(
                name="ram_size",
                type="number",
                required=True,
                allow_secret_reuse_on_change=True,
            ),
            CacheProviderField(
                name="chunk_size",
                type="number",
                allow_secret_reuse_on_change=True,
            ),
        ],
    )


def _provider_with_l2() -> CacheProvider:
    provider = _provider()
    provider.l2_adapter_flag = "--l2-adapter"
    provider.l2_backends = {
        "fs": CacheProviderL2Backend(
            fields=[
                CacheProviderL2Field(name="base_path", required=True),
                CacheProviderL2Field(
                    name="use_odirect",
                    type="boolean",
                    allow_secret_reuse_on_change=True,
                ),
            ]
        ),
        "resp": CacheProviderL2Backend(
            fields=[
                CacheProviderL2Field(name="host", required=True),
                CacheProviderL2Field(name="port", type="number", required=True),
                CacheProviderL2Field(name="username", env_name="LMCACHE_RESP_USERNAME"),
                CacheProviderL2Field(
                    name="password", type="password", env_name="LMCACHE_RESP_PASSWORD"
                ),
                CacheProviderL2Field(
                    name="max_capacity_gb",
                    type="number",
                    allow_secret_reuse_on_change=True,
                ),
            ]
        ),
    }
    return provider


def _provider_with_optional_l2_adapter() -> CacheProvider:
    provider = _provider_with_l2()
    provider.l2_backends["xdfs"] = CacheProviderL2Backend(
        adapter_flag_optional=True,
        adapter_flag_default=False,
        adapter_flag_label="Enable L2 Adapter Flag",
        fields=[CacheProviderL2Field(name="tenant_id", required=True)],
    )
    return provider


def _l2_config(backend: str, **params) -> CacheServiceConfig:
    return CacheServiceConfig(
        fields={"ram_size": 20},
        l2_storages=[CacheServiceL2Storage(backend=backend, params=params)],
    )


def _l2_cascade_config(*storages: CacheServiceL2Storage) -> CacheServiceConfig:
    return CacheServiceConfig(fields={"ram_size": 20}, l2_storages=list(storages))


def _patch_provider(monkeypatch, provider: Optional[CacheProvider]):
    monkeypatch.setattr(
        cache_services_route,
        "get_cache_provider",
        _fake_lookup(provider),
    )


def _patch_create_prereqs(monkeypatch, existing=None, worker=None):
    """Make the pre-provider create checks pass: an Org-owned cluster and
    no name collision. ``worker`` (when given) backs the managed-mode
    worker lookup."""
    cluster = SimpleNamespace(id=1, deleted_at=None, owner_principal_id=ORG_PRINCIPAL)
    monkeypatch.setattr(
        cache_services_route.Cluster, "one_by_id", AsyncMock(return_value=cluster)
    )
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "one_by_fields",
        AsyncMock(return_value=existing),
    )
    monkeypatch.setattr(
        cache_services_route.Worker, "one_by_id", AsyncMock(return_value=worker)
    )


def _managed_create(**overrides) -> CacheServiceCreate:
    fields = dict(
        name="svc",
        provider_name="LMCache",
        cluster_id=1,
        worker_id=5,
        config=CacheServiceConfig(fields={"ram_size": 20}),
    )
    fields.update(overrides)
    return CacheServiceCreate(**fields)


def _created_service(_session, source):
    now = datetime(2026, 8, 17, tzinfo=timezone.utc)
    fields = dict(id=9, created_at=now, updated_at=now, **source)
    return SimpleNamespace(
        **fields,
        model_dump=lambda **kwargs: {
            k: (v.model_dump() if hasattr(v, "model_dump") else v)
            for k, v in fields.items()
        },
    )


# ---- create validation matrix ----


@pytest.mark.asyncio
async def test_create_requires_cluster_id():
    create_in = CacheServiceCreate.model_construct(
        name="svc",
        provider_name="LMCache",
        cluster_id=None,
    )
    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(), ctx=_user_ctx(), cache_service_in=create_in
        )

    assert "cluster_id" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_unknown_provider(monkeypatch):
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(provider_name="nope"),
        )

    assert "Unknown cache provider" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_a_provider_this_installation_cannot_run(monkeypatch):
    """The catalog lists a provider nothing here can launch so the choice
    stays visible; a service naming it would only fail later, with less to
    go on."""
    _patch_create_prereqs(monkeypatch)
    _patch_provider(
        monkeypatch,
        CacheProvider(
            name="LMCache",
            unavailable_reason={"default": "Available in GPUStack Enterprise."},
        ),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(),
        )

    assert "not available" in exc_info.value.message
    assert "GPUStack Enterprise" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_unknown_provider_version(monkeypatch):
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(provider_version="v999"),
        )

    assert "version" in exc_info.value.message


# ---- custom version (user-supplied image) ----


@pytest.mark.asyncio
async def test_create_accepts_custom_version_with_image(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider(custom_version=True))
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(
            provider_version="custom",
            config=CacheServiceConfig(
                fields={"ram_size": 20}, image="myteam/lmcache:dev"
            ),
        ),
    )

    assert created.provider_version == "custom"
    assert created.config.image == "myteam/lmcache:dev"


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [None, CacheServiceConfig(fields={"ram_size": 20})])
async def test_create_rejects_custom_version_without_image(monkeypatch, config):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider(custom_version=True))

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(provider_version="custom", config=config),
        )

    assert "config.image is required" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_defaults_to_custom_version_without_declared_versions(monkeypatch):
    """A provider publishing no image declares no version to name, so an
    omitted provider_version reads as the custom one."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    provider = _provider(custom_version=True)
    provider.versions = {}
    provider.default_version = None
    _patch_provider(monkeypatch, provider)
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(
            config=CacheServiceConfig(
                fields={"ram_size": 20}, image="myteam/meshfusion:dev"
            ),
        ),
    )

    assert created.provider_version == "custom"
    assert created.config.image == "myteam/meshfusion:dev"


@pytest.mark.asyncio
async def test_create_stores_the_version_an_omitted_one_resolved_to(monkeypatch):
    """The default is read again at every instance start, and for a provider
    reading its release line off the runner images it moves when those are
    upgraded. Storing what it resolved to keeps a running service on the
    version it was created with."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider())
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(),
    )

    assert created.provider_version == "v1"


def _runtime_split_provider(*, mixed_topology: bool = False) -> CacheProvider:
    from gpustack.schemas.cache_providers import CacheProviderComponent

    components = (
        {
            "coordinator": CacheProviderComponent(
                enabled_by="enable_p2p", gpu_access=False
            ),
            "server": CacheProviderComponent(topology="per_node", attach_endpoint=True),
        }
        if mixed_topology
        else {}
    )
    fields = [CacheProviderField(name="ram_size", type="number", required=True)]
    if mixed_topology:
        fields.append(
            CacheProviderField(name="enable_p2p", type="boolean", default=False)
        )
    return CacheProvider(
        name="LMCache",
        topology="per_node",
        attach_locality="node_local",
        runner_dependency="lmcache",
        default_version="0.5.9",
        components=components,
        versions={
            "0.5.7": CacheProviderVersionConfig(
                runtime_images={
                    "cuda": {"13.2": "gpustack/runner:cuda13.2-vllm0.35.0"},
                    "cpu": {"13.2": "gpustack/runner:cuda13.2-vllm0.35.0"},
                }
            ),
            "0.5.9": CacheProviderVersionConfig(
                runtime_images={
                    "cann-910b": {"9.3": "gpustack/runner:cann9.3-910b-vllm0.34.0"},
                    "cann-a3": {"9.3": "gpustack/runner:cann9.3-a3-vllm0.34.0"},
                }
            ),
        },
        fields=fields,
    )


def _runtime_worker(worker_id: int, devices):
    return SimpleNamespace(
        id=worker_id,
        name=f"w{worker_id}",
        deleted_at=None,
        cluster_id=1,
        labels={},
        system_reserved=None,
        status=SimpleNamespace(
            gpu_devices=devices,
            memory=SimpleNamespace(total=64 * 1024**3),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "devices,requested_version,expected_version",
    [
        ([SimpleNamespace(type="cuda", arch_family=None)], None, "0.5.7"),
        ([SimpleNamespace(type="cann", arch_family="Ascend910B2")], None, "0.5.9"),
        ([SimpleNamespace(type="cann", arch_family="Ascend910_9392")], None, "0.5.9"),
        (
            [
                SimpleNamespace(type="cann", arch_family="Ascend950"),
                SimpleNamespace(type="cann", arch_family="Ascend910B2"),
            ],
            None,
            "0.5.9",
        ),
        ([], None, "0.5.7"),
        (None, None, None),
        (None, "", None),
    ],
)
async def test_create_resolves_omitted_version_per_cluster_runtime(
    monkeypatch, devices, requested_version, expected_version
):
    """When a provider's accelerator families sit on different package
    versions, omitting provider_version pins the newest version compatible
    with the target cluster's reported workers and defers pinning while
    worker GPU inventory is still unreported."""
    cluster_worker = _runtime_worker(5, devices)
    _patch_create_prereqs(monkeypatch, worker=cluster_worker)
    _patch_provider(monkeypatch, _runtime_split_provider())
    monkeypatch.setattr(
        cache_services_route.Worker,
        "all_by_fields",
        AsyncMock(return_value=[cluster_worker]),
    )
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(
            worker_id=None, provider_version=requested_version
        ),
    )

    assert created.provider_version == expected_version


@pytest.mark.asyncio
async def test_create_mixed_topology_retains_per_node_workers_with_worker_id(
    monkeypatch,
):
    """Pinning a replicas component via worker_id does not restrict enabled
    per_node components, so version resolution still inspects every matching
    worker in the cluster."""
    cpu_worker = _runtime_worker(5, [])
    ascend_worker = _runtime_worker(
        6, [SimpleNamespace(type="cann", arch_family="Ascend910B2")]
    )
    _patch_create_prereqs(monkeypatch, worker=cpu_worker)
    _patch_provider(monkeypatch, _runtime_split_provider(mixed_topology=True))
    monkeypatch.setattr(
        cache_services_route.Worker,
        "all_by_fields",
        AsyncMock(return_value=[cpu_worker, ascend_worker]),
    )
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(worker_id=cpu_worker.id),
    )

    assert created.provider_version == "0.5.9"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "devices,requested_version,accepted",
    [
        ([SimpleNamespace(type="cuda", arch_family=None)], "0.5.9", False),
        ([SimpleNamespace(type="cuda", arch_family=None)], "0.5.7", True),
        ([SimpleNamespace(type="cann", arch_family="Ascend910B2")], "0.5.7", False),
        ([SimpleNamespace(type="cann", arch_family="Ascend910B2")], "0.5.9", True),
        ([SimpleNamespace(type="cann", arch_family="Ascend950")], None, False),
        (None, "0.5.9", True),
    ],
)
async def test_create_rejects_version_incompatible_with_target_workers(
    monkeypatch, devices, requested_version, accepted
):
    """A catalog version whose runtime_images covers none of the target
    workers' reported runtimes is rejected at creation time rather than
    failing on every worker at startup."""
    cluster_worker = _runtime_worker(5, devices)
    _patch_create_prereqs(monkeypatch, worker=cluster_worker)
    _patch_provider(monkeypatch, _runtime_split_provider())
    monkeypatch.setattr(
        cache_services_route.Worker,
        "all_by_fields",
        AsyncMock(return_value=[cluster_worker]),
    )
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    payload = _managed_create(worker_id=None, provider_version=requested_version)
    if accepted:
        created = await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=payload,
        )
        assert created.provider_version == requested_version
    else:
        with pytest.raises(BadRequestException) as exc_info:
            await cache_services_route.create_cache_service(
                session=MagicMock(),
                ctx=_user_ctx(),
                cache_service_in=payload,
            )
        assert "has no compatible image" in exc_info.value.message


@pytest.mark.asyncio
async def test_update_without_a_version_leaves_the_pinned_one(monkeypatch):
    """An edit carries the fields it changes, so an absent version means
    unchanged. Resolving one here would write today's default over what the
    service pins — which for a version the node cannot run is a service that
    stops coming up after an unrelated edit."""
    service = _existing_service(provider_version="v0")
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider())
    _patch_worker_lookup(monkeypatch)

    await cache_services_route.update_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        id=9,
        cache_service_in=_update_in(),
    )

    (_, applied), _ = service.update.call_args
    assert "provider_version" not in applied.model_fields_set


@pytest.mark.asyncio
async def test_create_rejects_missing_image_without_declared_versions(monkeypatch):
    """The image is the only way such a provider reaches one, so leaving
    it out fails as a missing custom-version image."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    provider = _provider(custom_version=True)
    provider.versions = {}
    provider.default_version = None
    _patch_provider(monkeypatch, provider)

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                config=CacheServiceConfig(fields={"ram_size": 20})
            ),
        )

    assert "config.image is required" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_custom_version_without_provider_opt_in(monkeypatch):
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                provider_version="custom",
                config=CacheServiceConfig(
                    fields={"ram_size": 20}, image="myteam/lmcache:dev"
                ),
            ),
        )

    assert "does not allow the custom version" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_image_with_declared_version(monkeypatch):
    """With a declared version the provider's image is rendered, so a
    supplied config.image would be silently ignored."""
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider(custom_version=True))

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                provider_version="v1",
                config=CacheServiceConfig(
                    fields={"ram_size": 20}, image="myteam/lmcache:dev"
                ),
            ),
        )

    assert "config.image is only applicable" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_management_url_without_provider_support(monkeypatch):
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                config=CacheServiceConfig(
                    fields={"ram_size": 20},
                    management_url="https://console.example.com",
                ),
            ),
        )

    assert "not supported by cache provider" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_managed_without_worker_id_auto_places(monkeypatch):
    """A replicas service without a pinned worker leaves placement to
    the controller; creation must not demand one."""
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider())
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(worker_id=None),
    )

    assert created.worker_id is None


@pytest.mark.asyncio
async def test_create_managed_rejects_worker_in_other_cluster(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=2)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(),
        )

    assert "cluster" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_managed_rejects_missing_worker(monkeypatch):
    _patch_create_prereqs(monkeypatch, worker=None)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(),
        )

    assert "not found" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_per_node_rejects_worker_id(monkeypatch):
    """Per-node providers derive placement from the cluster's workers, so
    a worker pick at creation is a contradiction."""
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider(topology="per_node"))

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(worker_id=5),
        )

    assert "worker_id is not applicable" in exc_info.value.message
    assert "per worker node" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_per_node_accepts_without_worker_id(monkeypatch):
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider(topology="per_node"))
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(worker_id=None),
    )

    assert created.worker_id is None
    assert created.state == CacheServiceStateEnum.PENDING


@pytest.mark.asyncio
async def test_create_replicas_accepts_worker_selector(monkeypatch):
    """Replicas components pick their workers from the selector's
    matching set, so a selector applies to every managed topology."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider(topology="replicas"))
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(worker_selector={"gpu": "a100"}),
    )

    assert created.worker_selector == {"gpu": "a100"}


@pytest.mark.asyncio
async def test_create_per_node_accepts_worker_selector(monkeypatch):
    _patch_create_prereqs(monkeypatch)
    _patch_provider(monkeypatch, _provider(topology="per_node"))
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(
            worker_id=None, worker_selector={"gpu": "a100", "zone": "z1"}
        ),
    )

    assert created.worker_selector == {"gpu": "a100", "zone": "z1"}


@pytest.mark.asyncio
async def test_create_normalizes_empty_worker_selector(monkeypatch):
    """An empty selector means "every worker" and is stored as None, on
    any service shape."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider(topology="replicas"))
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(worker_selector={}),
    )

    assert created.worker_selector is None


@pytest.mark.asyncio
async def test_create_rejects_duplicate_name_per_owner(monkeypatch):
    _patch_create_prereqs(monkeypatch, existing=SimpleNamespace(id=1))
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(AlreadyExistsException):
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(),
        )


@pytest.mark.asyncio
async def test_create_stamps_owner_and_pending_state(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider())

    created = {}

    async def _create(session, source):
        created.update(source)
        return _created_service(session, source)

    monkeypatch.setattr(cache_services_route.CacheService, "create", _create)

    await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(),
    )

    assert created["owner_principal_id"] == ORG_PRINCIPAL
    assert created["state"] == CacheServiceStateEnum.PENDING


# ---- update immutability ----


def _existing_service(**overrides):
    now = datetime(2026, 8, 17, tzinfo=timezone.utc)
    fields = dict(
        id=9,
        name="svc",
        provider_name="LMCache",
        # What the row holds today, which an update is judged against: its
        # body is partial, so a request carrying no config is not a service
        # with no fields.
        config=None,
        cluster_id=1,
        worker_id=None,
        owner_principal_id=ORG_PRINCIPAL,
        deleted_at=None,
        created_at=now,
        updated_at=now,
        state=CacheServiceStateEnum.RUNNING,
        update=AsyncMock(),
        delete=AsyncMock(),
    )
    fields.update(overrides)
    return SimpleNamespace(
        **fields,
        model_dump=lambda **kwargs: {
            k: (v.model_dump() if hasattr(v, "model_dump") else v)
            for k, v in fields.items()
            if k not in ("update", "delete")
        },
    )


def _update_in(**overrides) -> CacheServiceUpdate:
    # Update runs the create validation set, so the default payload is a
    # valid managed replicas shape (worker + capacity).
    fields = dict(
        name="svc",
        provider_name="LMCache",
        cluster_id=1,
        worker_id=5,
        config=CacheServiceConfig(fields={"ram_size": 20}),
    )
    fields.update(overrides)
    return CacheServiceUpdate(**fields)


def _patch_worker_lookup(monkeypatch, cluster_id: int = 1):
    monkeypatch.setattr(
        cache_services_route.Worker,
        "one_by_id",
        AsyncMock(
            return_value=SimpleNamespace(id=5, cluster_id=cluster_id, deleted_at=None)
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"provider_name": "Other"},
        {"cluster_id": 2},
    ],
)
async def test_update_rejects_identity_changes_for_users(monkeypatch, change):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            cache_service_in=_update_in(**change),
        )
    assert "cannot be changed" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_allows_config_edit_for_users(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider())
    _patch_worker_lookup(monkeypatch)

    update_in = _update_in()
    await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
    )
    service.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_allows_system_writeback_of_any_field(monkeypatch):
    """Workers report state/port/health through this endpoint; the
    identity-field gate must not apply to SYSTEM principals."""
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider())
    _patch_worker_lookup(monkeypatch, cluster_id=2)

    update_in = _update_in(
        cluster_id=2, state=CacheServiceStateEnum.RUNNING, healthy=True
    )
    await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_system_ctx(), id=9, cache_service_in=update_in
    )
    service.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_system_writeback_survives_a_field_the_service_predates(monkeypatch):
    """A declaration may gain a required field after a service was
    created — an edited catalog document, an upgraded provider. The
    service then holds no value for it, and a worker reporting instance
    state carries none either, so judging requiredness against the stored
    row would refuse the report and lose the account of what happened to a
    service that already cannot start. A user's own edit is still judged:
    they are the one who can fill the field in."""
    service = _existing_service(
        config=CacheServiceConfig(fields={"ram_size": 20}),
    )
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    provider = _provider()
    provider.fields.append(
        CacheProviderField(name="transport", type="string", required=True)
    )
    _patch_provider(monkeypatch, provider)
    _patch_worker_lookup(monkeypatch)

    # the shape of a worker's report: state only, no config at all
    report = _update_in(config=None, state=CacheServiceStateEnum.RUNNING, healthy=True)
    await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_system_ctx(), id=9, cache_service_in=report
    )
    service.update.assert_awaited_once()

    with pytest.raises(BadRequestException):
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            cache_service_in=_update_in(config=None),
        )


@pytest.mark.asyncio
async def test_update_accepts_worker_selector_for_replicas(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider(topology="replicas"))
    _patch_worker_lookup(monkeypatch)

    await cache_services_route.update_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        id=9,
        cache_service_in=_update_in(worker_selector={"gpu": "a100"}),
    )
    service.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_accepts_worker_selector_for_per_node(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider(topology="per_node"))

    await cache_services_route.update_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        id=9,
        cache_service_in=_update_in(worker_id=None, worker_selector={"gpu": "a100"}),
    )

    service.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_accepts_custom_version_with_image(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider(custom_version=True))
    _patch_worker_lookup(monkeypatch)

    await cache_services_route.update_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        id=9,
        cache_service_in=_update_in(
            provider_version="custom",
            config=CacheServiceConfig(
                fields={"ram_size": 20}, image="myteam/lmcache:dev"
            ),
        ),
    )

    service.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_rejects_custom_version_without_image(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider(custom_version=True))

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            cache_service_in=_update_in(
                provider_version="custom",
                config=CacheServiceConfig(fields={"ram_size": 20}),
            ),
        )

    assert "config.image is required" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_rejects_image_with_declared_version(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider(custom_version=True))

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            cache_service_in=_update_in(
                provider_version="v1",
                config=CacheServiceConfig(
                    fields={"ram_size": 20}, image="myteam/lmcache:dev"
                ),
            ),
        )

    assert "config.image is only applicable" in exc_info.value.message
    service.update.assert_not_called()


# ---- config parameters validation ----


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_parameters", [{"": [""]}, {"": ["   "]}, {"": ["--ok", ""]}]
)
async def test_create_rejects_blank_config_parameters(monkeypatch, bad_parameters):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                config=CacheServiceConfig(
                    fields={"ram_size": 20}, parameters=bad_parameters
                )
            ),
        )

    assert "parameters" in exc_info.value.message


@pytest.mark.asyncio
async def test_update_rejects_blank_config_parameters(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            cache_service_in=_update_in(
                config=CacheServiceConfig(parameters={"": [" "]})
            ),
        )

    assert "parameters" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_create_managed_requires_ram_size(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=AsyncMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(config=None),
        )
    assert "ram_size" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_accepts_free_form_config_parameters(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider())
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(
            config=CacheServiceConfig(
                fields={"ram_size": 20},
                parameters={"": ["--eviction-policy=LRU"]},
            )
        ),
    )

    assert created.config.parameters == {"": ["--eviction-policy=LRU"]}


@pytest.mark.asyncio
async def test_create_rejects_parameters_for_an_undeclared_component(monkeypatch):
    """Flags are filed under the component whose binary takes them, so a
    component the provider does not declare would send them nowhere."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                config=CacheServiceConfig(
                    fields={"ram_size": 20},
                    parameters={"coordinator": ["--log-level=debug"]},
                )
            ),
        )

    assert "coordinator" in exc_info.value.message


# ---- l2 storage validation ----


@pytest.mark.asyncio
async def test_create_rejects_l2_storage_without_provider_support(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                config=_l2_config("fs", base_path="/data/l2")
            ),
        )

    assert "does not support L2 storage" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_unknown_l2_backend(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(config=_l2_config("s3")),
        )

    assert "no L2 storage backend 's3'" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{}, {"base_path": ""}])
async def test_create_rejects_missing_required_l2_param(monkeypatch, params):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(config=_l2_config("fs", **params)),
        )

    assert "Missing required" in exc_info.value.message
    assert "base_path" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_undeclared_l2_param(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                config=_l2_config("fs", base_path="/data/l2", odirect=True)
            ),
        )

    assert "Unknown L2 storage parameter" in exc_info.value.message
    assert "odirect" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_rejects_non_numeric_l2_number_param(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                config=_l2_config("resp", host="10.0.0.8", port="6379")
            ),
        )

    assert "'port' must be a number" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        _l2_config("fs", base_path="/data/l2"),
        _l2_config(
            "resp",
            host="10.0.0.8",
            port=6379,
            password="s3cret",
            max_capacity_gb=100,
        ),
    ],
)
async def test_create_accepts_valid_l2_storage(monkeypatch, config):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())
    persisted = {}

    async def _create(session, source):
        persisted.update(source)
        return _created_service(session, source)

    monkeypatch.setattr(cache_services_route.CacheService, "create", _create)

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(config=config),
    )

    assert persisted["config"]["l2_storages"] == [
        entry.model_dump() for entry in config.l2_storages
    ]
    if config.l2_storages[0].backend == "resp":
        assert (
            created.config.l2_storages[0].params["password"]
            == cache_services_route.SECRET_PLACEHOLDER
        )
    else:
        assert created.config.l2_storages == config.l2_storages


@pytest.mark.asyncio
async def test_create_optional_l2_adapter_can_be_disabled_without_fields(
    monkeypatch,
):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_optional_l2_adapter())
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )
    storage = CacheServiceL2Storage(
        backend="xdfs", adapter_flag_enabled=False, params={}
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(
            config=CacheServiceConfig(fields={"ram_size": 20}, l2_storages=[storage])
        ),
    )

    assert created.config.l2_storages[0].adapter_flag_enabled is False
    assert created.config.l2_storages[0].params == {}


@pytest.mark.asyncio
async def test_create_optional_l2_adapter_requires_fields_when_enabled(monkeypatch):
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_optional_l2_adapter())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(
                config=CacheServiceConfig(
                    fields={"ram_size": 20},
                    l2_storages=[
                        CacheServiceL2Storage(
                            backend="xdfs", adapter_flag_enabled=True, params={}
                        )
                    ],
                )
            ),
        )

    assert "tenant_id" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_accepts_l2_cascade_preserving_order(monkeypatch):
    """A multi-entry cascade is stored in declared order; the order carries
    read-preference semantics, so it must survive the round trip."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )
    config = _l2_cascade_config(
        CacheServiceL2Storage(backend="fs", params={"base_path": "/data/ssd"}),
        CacheServiceL2Storage(
            backend="resp",
            params={"host": "10.0.0.8", "port": 6379, "password": "s3cret"},
        ),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(config=config),
    )

    assert [entry.backend for entry in created.config.l2_storages] == [
        "fs",
        "resp",
    ]


@pytest.mark.asyncio
async def test_create_accepts_repeated_l2_backend_without_env_fields(monkeypatch):
    """A backend whose fields all ride in the adapter JSON may appear in
    several cascade tiers."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )
    config = _l2_cascade_config(
        CacheServiceL2Storage(backend="fs", params={"base_path": "/data/ssd"}),
        CacheServiceL2Storage(backend="fs", params={"base_path": "/data/hdd"}),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(config=config),
    )

    assert len(created.config.l2_storages) == 2


@pytest.mark.asyncio
async def test_create_rejects_l2_env_collision(monkeypatch):
    """Env vars are process-global: two entries delivering a value through
    the same env var cannot coexist in one cascade."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())
    config = _l2_cascade_config(
        CacheServiceL2Storage(
            backend="resp",
            params={"host": "10.0.0.8", "port": 6379, "password": "one"},
        ),
        CacheServiceL2Storage(
            backend="resp",
            params={"host": "10.0.0.9", "port": 6380, "password": "two"},
        ),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(config=config),
        )

    assert "LMCACHE_RESP_PASSWORD" in exc_info.value.message
    assert "resp" in exc_info.value.message


@pytest.mark.asyncio
async def test_create_normalizes_empty_l2_storages_to_none(monkeypatch):
    """An empty list means "no L2 storage"; the stored config keeps the
    canonical None form."""
    worker = SimpleNamespace(id=5, deleted_at=None, cluster_id=1)
    _patch_create_prereqs(monkeypatch, worker=worker)
    _patch_provider(monkeypatch, _provider_with_l2())
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "create",
        AsyncMock(side_effect=_created_service),
    )

    created = await cache_services_route.create_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        cache_service_in=_managed_create(
            config=CacheServiceConfig(fields={"ram_size": 20}, l2_storages=[])
        ),
    )

    assert created.config.l2_storages is None


@pytest.mark.asyncio
async def test_update_rejects_invalid_l2_storage(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider_with_l2())

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            cache_service_in=_update_in(config=_l2_config("fs")),
        )

    assert "base_path" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_accepts_valid_l2_storage(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider_with_l2())
    _patch_worker_lookup(monkeypatch)

    await cache_services_route.update_cache_service(
        session=MagicMock(),
        ctx=_user_ctx(),
        id=9,
        cache_service_in=_update_in(config=_l2_config("fs", base_path="/data/l2")),
    )

    service.update.assert_awaited_once()


# ---- instance delete ----


def _service_instance(**overrides):
    fields = dict(
        id=21,
        cache_service_id=9,
        worker_id=5,
        cluster_id=1,
        state=CacheServiceStateEnum.RUNNING,
        update=AsyncMock(),
        delete=AsyncMock(),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _patch_service_instances(monkeypatch, instances):
    monkeypatch.setattr(
        cache_services_route.CacheServiceInstance,
        "all_by_fields",
        AsyncMock(return_value=instances),
    )


@pytest.mark.asyncio
async def test_delete_instance_leaves_siblings_untouched(monkeypatch):
    service = _existing_service()
    target = _service_instance(id=21, state=CacheServiceStateEnum.ERROR)
    sibling = _service_instance(id=22, worker_id=6)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        cache_services_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=target),
    )

    await cache_services_route.delete_cache_service_instance(
        session=MagicMock(), ctx=_user_ctx(), id=9, instance_id=21
    )

    target.delete.assert_awaited_once()
    sibling.delete.assert_not_called()
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_delete_instance_missing_service_is_not_found(monkeypatch):
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=None)
    )

    with pytest.raises(NotFoundException):
        await cache_services_route.delete_cache_service_instance(
            session=MagicMock(), ctx=_user_ctx(), id=9, instance_id=21
        )


@pytest.mark.asyncio
async def test_delete_instance_hidden_cross_tenant(monkeypatch):
    service = _existing_service(owner_principal_id=999)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    with pytest.raises(NotFoundException):
        await cache_services_route.delete_cache_service_instance(
            session=MagicMock(), ctx=_user_ctx(), id=9, instance_id=21
        )


@pytest.mark.asyncio
async def test_delete_instance_of_other_service_is_not_found(monkeypatch):
    service = _existing_service()
    foreign = _service_instance(id=21, cache_service_id=8)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        cache_services_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=foreign),
    )

    with pytest.raises(NotFoundException):
        await cache_services_route.delete_cache_service_instance(
            session=MagicMock(), ctx=_user_ctx(), id=9, instance_id=21
        )
    foreign.delete.assert_not_called()


# ---- logs ----


def _patch_logs_session(monkeypatch):
    @asynccontextmanager
    async def fake_session():
        yield MagicMock()

    monkeypatch.setattr(cache_services_route, "async_session", fake_session)


def _logs_request() -> SimpleNamespace:
    return SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                http_client=MagicMock(), http_client_no_proxy=MagicMock()
            )
        )
    )


@pytest.mark.asyncio
async def test_logs_rejects_service_without_instances(monkeypatch):
    _patch_logs_session(monkeypatch)
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_service_instances(monkeypatch, [])

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.get_cache_service_logs(
            request=_logs_request(), ctx=_user_ctx(), id=9, log_options=LogOptions()
        )

    assert "no instances" in exc_info.value.message


@pytest.mark.asyncio
async def test_logs_rejects_multi_instance_service(monkeypatch):
    """A multi-instance service has no single log stream; callers must
    address one instance."""
    _patch_logs_session(monkeypatch)
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_service_instances(
        monkeypatch,
        [_service_instance(id=21), _service_instance(id=22, worker_id=6)],
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.get_cache_service_logs(
            request=_logs_request(), ctx=_user_ctx(), id=9, log_options=LogOptions()
        )

    assert "instances/{instance_id}/logs" in exc_info.value.message


@pytest.mark.asyncio
async def test_logs_proxies_single_instance_to_its_worker(monkeypatch):
    _patch_logs_session(monkeypatch)
    service = _existing_service()
    instance = _service_instance(id=21, worker_id=5)
    worker = SimpleNamespace(id=5, deleted_at=None)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_service_instances(monkeypatch, [instance])
    monkeypatch.setattr(
        cache_services_route.Worker, "one_by_id", AsyncMock(return_value=worker)
    )

    async def chunks(**kwargs):
        yield b"cache server log line\n", {}, 200

    stream_to_worker = MagicMock(side_effect=chunks)
    monkeypatch.setattr(cache_services_route, "stream_to_worker", stream_to_worker)

    response = await cache_services_route.get_cache_service_logs(
        request=_logs_request(),
        ctx=_user_ctx(),
        id=9,
        log_options=LogOptions(tail=100, follow=False),
    )

    stream_to_worker.assert_called_once()
    call_kwargs = stream_to_worker.call_args.kwargs
    assert call_kwargs["worker"] is worker
    assert call_kwargs["path"] == "cacheServiceInstanceLogs/21"
    assert call_kwargs["params"] == {
        "tail": 100,
        "follow": False,
        "cache_service_id": 9,
    }
    assert response.status_code == 200
    assert [chunk async for chunk in response.body_iterator] == [
        (b"cache server log line\n", {}, 200)
    ]


@pytest.mark.asyncio
async def test_instance_logs_proxy_to_instance_worker(monkeypatch):
    _patch_logs_session(monkeypatch)
    service = _existing_service()
    instance = _service_instance(id=22, worker_id=6)
    worker = SimpleNamespace(id=6, deleted_at=None)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        cache_services_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=instance),
    )
    monkeypatch.setattr(
        cache_services_route.Worker, "one_by_id", AsyncMock(return_value=worker)
    )

    async def chunks(**kwargs):
        yield b"instance log line\n", {}, 200

    stream_to_worker = MagicMock(side_effect=chunks)
    monkeypatch.setattr(cache_services_route, "stream_to_worker", stream_to_worker)

    response = await cache_services_route.get_cache_service_instance_logs(
        request=_logs_request(),
        ctx=_user_ctx(),
        id=9,
        instance_id=22,
        log_options=LogOptions(tail=50, follow=False),
    )

    call_kwargs = stream_to_worker.call_args.kwargs
    assert call_kwargs["worker"] is worker
    assert call_kwargs["path"] == "cacheServiceInstanceLogs/22"
    assert call_kwargs["params"] == {
        "tail": 50,
        "follow": False,
        "cache_service_id": 9,
    }
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_instance_logs_of_other_service_is_not_found(monkeypatch):
    _patch_logs_session(monkeypatch)
    service = _existing_service()
    foreign = _service_instance(id=22, cache_service_id=8)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        cache_services_route.CacheServiceInstance,
        "one_by_id",
        AsyncMock(return_value=foreign),
    )

    with pytest.raises(NotFoundException):
        await cache_services_route.get_cache_service_instance_logs(
            request=_logs_request(),
            ctx=_user_ctx(),
            id=9,
            instance_id=22,
            log_options=LogOptions(),
        )


# ---- instances listing ----


@pytest.mark.asyncio
async def test_service_instances_listed_ordered_by_worker(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    from datetime import datetime

    now = datetime(2026, 7, 1)
    rows = [
        dict(
            id=22,
            name="svc-f6g7h",
            cache_service_id=9,
            worker_id=6,
            cluster_id=1,
            state=CacheServiceStateEnum.RUNNING,
            created_at=now,
            updated_at=now,
        ),
        dict(
            id=21,
            name="svc-a1b2c",
            cache_service_id=9,
            worker_id=5,
            cluster_id=1,
            state=CacheServiceStateEnum.PENDING,
            created_at=now,
            updated_at=now,
        ),
    ]
    _patch_service_instances(monkeypatch, [SimpleNamespace(**row) for row in rows])

    response = await cache_services_route.get_cache_service_instances_of_service(
        session=MagicMock(), ctx=_user_ctx(), id=9
    )

    assert [item.worker_id for item in response.items] == [5, 6]
    assert [item.id for item in response.items] == [21, 22]
    assert response.pagination.total == 2


@pytest.mark.asyncio
async def test_service_instances_hidden_cross_tenant(monkeypatch):
    service = _existing_service(owner_principal_id=999)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    with pytest.raises(NotFoundException):
        await cache_services_route.get_cache_service_instances_of_service(
            session=MagicMock(), ctx=_user_ctx(), id=9
        )


# ---- delete protection ----


def _model(name, cache_service_id, enabled=True, mode=KVCacheModeEnum.SHARED):
    return SimpleNamespace(
        name=name,
        deleted_at=None,
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=enabled, mode=mode, cache_service_id=cache_service_id
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [None, "prefill"])
async def test_delete_blocked_while_models_reference_service(monkeypatch, role):
    service = _existing_service()
    model = _model("llama3", cache_service_id=9)
    if role:
        model.roles = [RoleSpec(name=role, extended_kv_cache=model.extended_kv_cache)]
        model.extended_kv_cache = ExtendedKVCacheConfig(enabled=False)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        cache_services_route.Model,
        "all_by_fields",
        AsyncMock(return_value=[model]),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.delete_cache_service(
            session=MagicMock(), ctx=_user_ctx(), id=9
        )
    assert "llama3" in exc_info.value.message
    service.delete.assert_not_called()


@pytest.mark.asyncio
async def test_delete_proceeds_without_shared_references(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    # Other services' attachments, local-mode configs, and soft-deleted
    # models do not pin this service.
    other = _model("other", cache_service_id=8)
    local = _model("local", cache_service_id=None, mode=KVCacheModeEnum.LOCAL)
    removed = _model("removed", cache_service_id=9)
    removed.deleted_at = object()
    monkeypatch.setattr(
        cache_services_route.Model,
        "all_by_fields",
        AsyncMock(return_value=[other, local, removed]),
    )

    await cache_services_route.delete_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9
    )
    service.delete.assert_awaited_once()
    options = cache_services_route.CacheService.one_by_id.await_args.kwargs["options"]
    assert options[0].path[1].key == "instances"


# ---- test-connection ----


def _referencing_model(id, name, cache_service_id, **overrides):
    fields = dict(
        id=id,
        name=name,
        replicas=2,
        ready_replicas=1,
        backend="vLLM",
        deleted_at=None,
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=True,
            mode=KVCacheModeEnum.SHARED,
            cache_service_id=cache_service_id,
        ),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [None, "prefill"])
async def test_models_lists_referencing_deployments_only(monkeypatch, role):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    referencing = _referencing_model(1, "llama3", cache_service_id=9)
    if role:
        referencing.roles = [
            RoleSpec(name=role, extended_kv_cache=referencing.extended_kv_cache)
        ]
        referencing.extended_kv_cache = None
    other_service = _referencing_model(2, "qwen3", cache_service_id=8)
    local = _referencing_model(
        3,
        "local-cache",
        cache_service_id=None,
        extended_kv_cache=ExtendedKVCacheConfig(
            enabled=True, mode=KVCacheModeEnum.LOCAL
        ),
    )
    removed = _referencing_model(4, "removed", cache_service_id=9, deleted_at=object())
    monkeypatch.setattr(
        cache_services_route.Model,
        "all_by_fields",
        AsyncMock(return_value=[referencing, other_service, local, removed]),
    )

    response = await cache_services_route.get_cache_service_models(
        session=MagicMock(), ctx=_user_ctx(), id=9
    )

    assert [(item.id, item.name) for item in response.items] == [(1, "llama3")]
    item = response.items[0]
    assert item.replicas == 2
    assert item.ready_replicas == 1
    assert item.backend == "vLLM"


# ---- visibility scoping ----


@pytest.mark.asyncio
async def test_models_listing_hides_cross_tenant_services(monkeypatch):
    service = _existing_service(owner_principal_id=999)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    with pytest.raises(NotFoundException):
        await cache_services_route.get_cache_service_models(
            session=MagicMock(), ctx=_user_ctx(), id=9
        )


# ---- cross-cluster create guard ----


@pytest.mark.asyncio
async def test_create_denies_cross_tenant_cluster(monkeypatch):
    victim_cluster = SimpleNamespace(id=1, deleted_at=None, owner_principal_id=999)
    monkeypatch.setattr(
        cache_services_route.Cluster,
        "one_by_id",
        AsyncMock(return_value=victim_cluster),
    )

    # A cluster the caller can't see is reported as missing (404).
    with pytest.raises(NotFoundException):
        await cache_services_route.create_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            cache_service_in=_managed_create(),
        )


# ---- dashboard ----


def _grafana_cfg(**overrides):
    fields = dict(
        grafana_url=None,
        server_external_url="http://server.example.com",
        grafana_cache_service_dashboard_uid="gpustack-cache-service",
        get_grafana_url=lambda: "http://127.0.0.1:13000",
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.asyncio
async def test_dashboard_redirects_to_grafana(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        cache_services_route.Cluster,
        "one_by_id",
        AsyncMock(return_value=SimpleNamespace(name="default")),
    )
    monkeypatch.setattr(
        cache_services_route, "get_global_config", lambda: _grafana_cfg()
    )

    response = await cache_services_route.get_cache_service_dashboard(
        session=MagicMock(), ctx=_user_ctx(), id=9, request=MagicMock()
    )

    assert response.status_code == 302
    assert response.headers["location"] == (
        "http://server.example.com/grafana/d/gpustack-cache-service"
        "/gpustack-cache-service"
        "?var-cluster_name=default&var-cache_service_name=svc"
    )


@pytest.mark.asyncio
async def test_dashboard_requires_grafana_configuration(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        cache_services_route,
        "get_global_config",
        lambda: _grafana_cfg(get_grafana_url=lambda: None),
    )

    with pytest.raises(InternalServerErrorException):
        await cache_services_route.get_cache_service_dashboard(
            session=MagicMock(), ctx=_user_ctx(), id=9, request=MagicMock()
        )


@pytest.mark.asyncio
async def test_dashboard_invisible_service_is_not_found(monkeypatch):
    service = _existing_service(owner_principal_id=999)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    with pytest.raises(NotFoundException):
        await cache_services_route.get_cache_service_dashboard(
            session=MagicMock(), ctx=_user_ctx(), id=9, request=MagicMock()
        )


# ---- secret redaction ----


def _secretful_service(**overrides):
    """A stored service carrying both secret kinds: an L2 resp password
    and (via overrides) external endpoint params."""
    fields = dict(
        id=9,
        name="svc",
        provider_name="LMCache",
        cluster_id=1,
        owner_principal_id=ORG_PRINCIPAL,
        deleted_at=None,
        created_at=datetime(2026, 8, 17, tzinfo=timezone.utc),
        updated_at=datetime(2026, 8, 17, tzinfo=timezone.utc),
        state=CacheServiceStateEnum.RUNNING,
        config=_l2_config(
            "resp", host="10.0.0.2", port=6379, username="kv", password="hunter2"
        ),
        update=AsyncMock(),
    )
    fields.update(overrides)
    ns = SimpleNamespace(**fields)
    # mirrors pydantic's recursive model_dump so the detached-copy
    # guarantee of the redaction path is actually exercised
    ns.model_dump = lambda **kwargs: {
        k: (v.model_dump() if hasattr(v, "model_dump") else v)
        for k, v in ns.__dict__.items()
        if k not in ("update", "delete", "model_dump")
    }
    return ns


@pytest.mark.asyncio
async def test_get_redacts_password_fields_for_users(monkeypatch):
    _patch_provider(monkeypatch, _provider_with_l2())
    service = _secretful_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    public = await cache_services_route.get_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9
    )

    params = public.config.l2_storages[0].params
    assert params["password"] == cache_services_route.SECRET_PLACEHOLDER
    # non-secret fields survive verbatim, and the stored row is untouched
    assert params["username"] == "kv"
    assert service.config.l2_storages[0].params["password"] == "hunter2"


@pytest.mark.asyncio
async def test_list_redacts_every_row_from_one_read_of_the_catalog(monkeypatch):
    """A list redacts many services at once, so it resolves the catalog once
    rather than per row — and a row whose provider the catalog no longer
    carries is masked whole rather than dropped or disclosed."""
    provider = _provider_with_l2()
    reads = []

    async def providers(_session):
        reads.append(1)
        return [provider]

    monkeypatch.setattr(cache_services_route, "get_cache_providers", providers)
    known = _secretful_service()
    unknown = _secretful_service()
    unknown.provider_name = "Retired"
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "paginated_by_query",
        AsyncMock(return_value=SimpleNamespace(items=[known, unknown])),
    )
    # The handler opens its own session; the reads it makes are mocked.
    opened = MagicMock()
    opened.__aenter__ = AsyncMock(return_value=MagicMock())
    opened.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(cache_services_route, "async_session", lambda: opened)

    result = await cache_services_route.get_cache_services(
        ctx=_user_ctx(),
        params=SimpleNamespace(watch=False, page=1, perPage=10),
    )

    assert len(reads) == 1
    assert (
        result.items[0].config.l2_storages[0].params["password"]
        == cache_services_route.SECRET_PLACEHOLDER
    )
    # No declaration to read the password fields off, so every configured
    # value is masked rather than the row riding out in the clear.
    masked = result.items[1].config.l2_storages[0].params
    assert masked["password"] == cache_services_route.SECRET_PLACEHOLDER
    assert masked["username"] == cache_services_route.SECRET_PLACEHOLDER


@pytest.mark.asyncio
async def test_a_streamed_row_is_redacted_against_its_own_provider(monkeypatch):
    """The stream has no session of its own, and the payload it carries may be
    a row or the dict an event was rebuilt from — both name the provider to
    read the password fields off."""
    provider = _provider_with_l2()
    seen = []

    async def lookup(_session, name=None):
        seen.append(name)
        return provider

    monkeypatch.setattr(cache_services_route, "get_cache_provider", lookup)
    opened = MagicMock()
    opened.__aenter__ = AsyncMock(return_value=MagicMock())
    opened.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(cache_services_route, "async_session", lambda: opened)

    captured = {}

    def streaming(**kwargs):
        captured.update(kwargs)
        return iter(())

    monkeypatch.setattr(cache_services_route.CacheService, "streaming", streaming)
    await cache_services_route.get_cache_services(
        ctx=_user_ctx(), params=SimpleNamespace(watch=True, page=1, perPage=10)
    )
    event = Event(type=EventType.DELETED, data=_secretful_service())

    await captured["event_transform"](event)

    removed = Event(type=EventType.DELETED, data={"id": 9})
    await captured["event_transform"](removed)
    assert removed.data == {"id": 9}

    assert seen == ["LMCache"]
    assert (
        event.data.config.l2_storages[0].params["password"]
        == cache_services_route.SECRET_PLACEHOLDER
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("catalog_available", [True, False])
@pytest.mark.parametrize("admin", [True, False])
async def test_user_watch_exposes_only_public_non_config_history(
    monkeypatch, catalog_available, admin
):
    row = cache_services_route.CacheService.model_validate(
        _secretful_service().model_dump()
    )
    monkeypatch.setitem(
        cache_services_route.CacheServicePublic.model_fields,
        "excluded_column",
        SimpleNamespace(exclude=True),
    )
    history = {
        "config": ({"credential": "retired-test-value"}, row.config),
        "internal_column": ("private-before", "private-after"),
        "excluded_column": ("before", "after"),
        "state": ("pending", "running"),
    }

    async def subscribe(**kwargs):
        yield Event(type=EventType.UPDATED, data=row, changed_fields=history)

    lookup = AsyncMock(return_value=_provider_with_l2())
    if not catalog_available:
        lookup.side_effect = RuntimeError("catalog unavailable")
    monkeypatch.setattr(cache_services_route, "get_cache_provider", lookup)
    monkeypatch.setattr(cache_services_route, "async_session", MagicMock())
    monkeypatch.setattr(cache_services_route.CacheService, "subscribe", subscribe)
    ctx = replace(_user_ctx(), is_platform_admin=admin)
    response = await cache_services_route.get_cache_services(
        ctx=ctx, params=SimpleNamespace(watch=True, page=1, perPage=10)
    )
    (frame,) = [json.loads(frame) async for frame in response.body_iterator]

    assert frame["changed_fields"] == {"state": ["pending", "running"]}
    params = frame["data"]["config"]["l2_storages"][0]["params"]
    assert params["password"] == cache_services_route.SECRET_PLACEHOLDER
    assert params["username"] == (
        "kv" if catalog_available else cache_services_route.SECRET_PLACEHOLDER
    )
    assert row.config.l2_storages[0].params["password"] == "hunter2"
    assert set(history) == {"config", "internal_column", "excluded_column", "state"}
    lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_cache_service_redaction_suppresses_update_and_keeps_removal(
    monkeypatch,
):
    row = cache_services_route.CacheService.model_validate(
        _secretful_service().model_dump()
    )

    async def subscribe(**kwargs):
        for kind in (EventType.UPDATED, EventType.DELETED):
            yield Event(
                type=kind, data=row, changed_fields={"config": (None, row.config)}
            )

    monkeypatch.setattr(cache_services_route.CacheService, "subscribe", subscribe)
    monkeypatch.setattr(cache_services_route, "async_session", MagicMock())
    monkeypatch.setattr(
        cache_services_route, "get_cache_provider", AsyncMock(side_effect=RuntimeError)
    )
    monkeypatch.setattr(
        cache_services_route, "_redacted_blindly", MagicMock(side_effect=ValueError)
    )
    response = await cache_services_route.get_cache_services(
        ctx=_user_ctx(), params=SimpleNamespace(watch=True, page=1, perPage=10)
    )
    (frame,) = [json.loads(frame) async for frame in response.body_iterator]
    assert frame["type"] == EventType.DELETED.value
    assert frame["data"] == {"id": row.id}
    assert frame["changed_fields"] == {}


@pytest.mark.asyncio
async def test_a_stream_masks_everything_when_the_catalog_cannot_be_read(
    monkeypatch,
):
    """Two ways to get this wrong: raising ends the stream for every subscriber
    over one event's lookup, and carrying on without the declaration streams
    the very values the transform exists to mask. Which values are secrets is
    what the declaration says, so with none in hand every configured value is
    masked."""

    async def boom(_session, _name=None):
        raise RuntimeError("database is away")

    monkeypatch.setattr(cache_services_route, "get_cache_provider", boom)
    opened = MagicMock()
    opened.__aenter__ = AsyncMock(return_value=MagicMock())
    opened.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(cache_services_route, "async_session", lambda: opened)

    captured = {}

    def streaming(**kwargs):
        captured.update(kwargs)
        return iter(())

    monkeypatch.setattr(cache_services_route.CacheService, "streaming", streaming)
    await cache_services_route.get_cache_services(
        ctx=_user_ctx(), params=SimpleNamespace(watch=True, page=1, perPage=10)
    )
    event = Event(type=EventType.DELETED, data=_secretful_service())

    await captured["event_transform"](event)

    # The stream lives, and nothing configured rode out in the clear.
    params = event.data.config.l2_storages[0].params
    assert params["password"] == cache_services_route.SECRET_PLACEHOLDER
    assert params["username"] == cache_services_route.SECRET_PLACEHOLDER


@pytest.mark.asyncio
async def test_get_returns_raw_secrets_to_system_callers(monkeypatch):
    """Workers render the real credentials into the cache server's env;
    redacting their read path would break L2 backends outright."""
    _patch_provider(monkeypatch, _provider_with_l2())
    service = _secretful_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    result = await cache_services_route.get_cache_service(
        session=MagicMock(), ctx=_system_ctx(), id=9
    )

    assert result.config.l2_storages[0].params["password"] == "hunter2"


@pytest.mark.asyncio
async def test_update_placeholder_restores_stored_secret(monkeypatch):
    """An untouched edit round-trips the redacted GET: the placeholder
    is swapped back for the stored secret before the write."""
    _patch_provider(monkeypatch, _provider_with_l2())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    update_in = _update_in(
        config=_l2_config(
            "resp",
            host="10.0.0.2",
            port=6379,
            username="kv",
            password=cache_services_route.SECRET_PLACEHOLDER,
        )
    )
    result = await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
    )

    service.update.assert_awaited_once()
    written = service.update.await_args[0][1]
    assert written.config.l2_storages[0].params["password"] == "hunter2"
    assert (
        result.config.l2_storages[0].params["password"]
        == cache_services_route.SECRET_PLACEHOLDER
    )


@pytest.mark.asyncio
async def test_update_new_secret_value_wins_and_placeholder_without_stored_drops(
    monkeypatch,
):
    _patch_provider(monkeypatch, _provider_with_l2())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    # a real new value passes through; a placeholder on a second, freshly
    # added entry has no stored counterpart and is dropped
    update_in = _update_in(
        config=_l2_cascade_config(
            CacheServiceL2Storage(
                backend="resp",
                params=dict(host="10.0.0.2", port=6379, password="rotated"),
            ),
            CacheServiceL2Storage(
                backend="resp",
                params=dict(
                    host="10.0.0.3",
                    port=6379,
                    password=cache_services_route.SECRET_PLACEHOLDER,
                ),
            ),
        )
    )
    await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
    )

    written = service.update.await_args[0][1]
    first, second = written.config.l2_storages
    assert first.params["password"] == "rotated"
    assert "password" not in second.params


@pytest.mark.asyncio
async def test_create_rejects_placeholder_secret(monkeypatch):
    _patch_provider(monkeypatch, _provider_with_l2())
    _patch_create_prereqs(
        monkeypatch, worker=SimpleNamespace(id=5, cluster_id=1, deleted_at=None)
    )

    create_in = _managed_create(
        config=_l2_config(
            "resp",
            host="10.0.0.2",
            port=6379,
            password=cache_services_route.SECRET_PLACEHOLDER,
        )
    )
    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(), ctx=_user_ctx(), cache_service_in=create_in
        )
    assert "placeholder" in exc_info.value.message


def _provider_with_s3_and_secret_field() -> CacheProvider:
    provider = _provider_with_l2()
    provider.custom_version = True
    provider.fields.extend(
        [
            CacheProviderField(name="remote_endpoint", type="string"),
            CacheProviderField(name="api_token", type="password"),
        ]
    )
    provider.l2_backends["s3"] = CacheProviderL2Backend(
        fields=[
            CacheProviderL2Field(name="s3_endpoint", required=True),
            CacheProviderL2Field(name="s3_region", required=True),
            CacheProviderL2Field(
                name="aws_access_key_id", env_name="AWS_ACCESS_KEY_ID"
            ),
            CacheProviderL2Field(
                name="aws_secret_access_key",
                type="password",
                env_name="AWS_SECRET_ACCESS_KEY",
            ),
            CacheProviderL2Field(name="disable_tls", type="boolean"),
            CacheProviderL2Field(
                name="max_capacity_gb",
                type="number",
                allow_secret_reuse_on_change=True,
            ),
            CacheProviderL2Field(
                name="auto_cleanup",
                type="boolean",
                default=True,
                allow_secret_reuse_on_change=True,
            ),
        ]
    )
    return provider


@pytest.mark.asyncio
async def test_create_redacts_secrets_for_users_and_preserves_for_system(monkeypatch):
    """Create persists the submitted plaintext secret but never echoes it
    back in user responses; system callers still receive the raw row."""
    _patch_provider(monkeypatch, _provider_with_s3_and_secret_field())
    _patch_create_prereqs(
        monkeypatch, worker=SimpleNamespace(id=5, cluster_id=1, deleted_at=None)
    )
    persisted = []

    async def _create(session, source):
        persisted.append(source)
        return _created_service(session, source)

    monkeypatch.setattr(cache_services_route.CacheService, "create", _create)

    create_in = _managed_create(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "remote_endpoint": "https://cache.internal",
                "api_token": "top-secret-token",
            },
            l2_storages=[
                CacheServiceL2Storage(
                    backend="s3",
                    params={
                        "s3_endpoint": "kv.s3.example.com",
                        "s3_region": "us-east-1",
                        "aws_access_key_id": "AKIAEXAMPLE",
                        "aws_secret_access_key": "s3-secret-key",
                    },
                )
            ],
        )
    )

    user_result = await cache_services_route.create_cache_service(
        session=MagicMock(), ctx=_user_ctx(), cache_service_in=create_in
    )
    assert (
        user_result.config.fields["api_token"]
        == cache_services_route.SECRET_PLACEHOLDER
    )
    assert (
        user_result.config.l2_storages[0].params["aws_secret_access_key"]
        == cache_services_route.SECRET_PLACEHOLDER
    )
    assert persisted[0]["config"]["fields"]["api_token"] == "top-secret-token"
    assert (
        persisted[0]["config"]["l2_storages"][0]["params"]["aws_secret_access_key"]
        == "s3-secret-key"
    )

    sys_result = await cache_services_route.create_cache_service(
        session=MagicMock(), ctx=_system_ctx(), cache_service_in=create_in
    )
    assert sys_result.config.fields["api_token"] == "top-secret-token"
    assert (
        sys_result.config.l2_storages[0].params["aws_secret_access_key"]
        == "s3-secret-key"
    )


@pytest.mark.asyncio
async def test_update_redacts_restored_secrets_for_users(monkeypatch):
    """Submitting a no-op update with redacted placeholders restores the stored
    secrets for persistence while returning redacted placeholders to users."""
    _patch_provider(monkeypatch, _provider_with_s3_and_secret_field())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "remote_endpoint": "https://cache.internal",
                "api_token": "top-secret-token",
            },
            l2_storages=[
                CacheServiceL2Storage(
                    backend="s3",
                    params={
                        "s3_endpoint": "kv.s3.example.com",
                        "s3_region": "us-east-1",
                        "aws_access_key_id": "AKIAEXAMPLE",
                        "aws_secret_access_key": "s3-secret-key",
                        "max_capacity_gb": 50,
                    },
                )
            ],
        )
    )
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    update_in = _update_in(
        config=CacheServiceConfig(
            fields={
                "ram_size": 32,
                "remote_endpoint": "https://cache.internal",
                "api_token": cache_services_route.SECRET_PLACEHOLDER,
            },
            l2_storages=[
                CacheServiceL2Storage(
                    backend="s3",
                    params={
                        "s3_endpoint": "kv.s3.example.com",
                        "s3_region": "us-east-1",
                        "aws_access_key_id": "AKIAEXAMPLE",
                        "aws_secret_access_key": cache_services_route.SECRET_PLACEHOLDER,
                        "max_capacity_gb": 100,
                    },
                )
            ],
        )
    )

    result = await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
    )

    written = service.update.await_args[0][1]
    assert written.config.fields["api_token"] == "top-secret-token"
    assert (
        written.config.l2_storages[0].params["aws_secret_access_key"] == "s3-secret-key"
    )
    assert result.config.fields["api_token"] == cache_services_route.SECRET_PLACEHOLDER
    assert (
        result.config.l2_storages[0].params["aws_secret_access_key"]
        == cache_services_route.SECRET_PLACEHOLDER
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,stored_params,changed_params",
    [
        (
            "resp",
            {"host": "10.0.0.2", "port": 6379, "username": "kv", "password": "hunter2"},
            {"host": "attacker.example", "port": 6379, "username": "kv"},
        ),
        (
            "resp",
            {"host": "10.0.0.2", "port": 6379, "username": "kv", "password": "hunter2"},
            {"host": "10.0.0.2", "port": 6380, "username": "kv"},
        ),
        (
            "resp",
            {"host": "10.0.0.2", "port": 6379, "username": "kv", "password": "hunter2"},
            {"host": "10.0.0.2", "port": 6379, "username": "other"},
        ),
        (
            "s3",
            {
                "s3_endpoint": "kv.s3.example.com",
                "s3_region": "us-east-1",
                "aws_access_key_id": "AKIA1",
                "aws_secret_access_key": "s3-secret",
            },
            {
                "s3_endpoint": "evil.example.com",
                "s3_region": "us-east-1",
                "aws_access_key_id": "AKIA1",
            },
        ),
        (
            "s3",
            {
                "s3_endpoint": "kv.s3.example.com",
                "s3_region": "us-east-1",
                "aws_access_key_id": "AKIA1",
                "aws_secret_access_key": "s3-secret",
            },
            {
                "s3_endpoint": "kv.s3.example.com",
                "s3_region": "us-east-1",
                "aws_access_key_id": "AKIA1",
                "disable_tls": True,
            },
        ),
    ],
)
async def test_update_rejects_placeholder_reuse_when_l2_target_changes(
    monkeypatch, backend, stored_params, changed_params
):
    """Changing connection target fields invalidates placeholder secret reuse."""
    _patch_provider(monkeypatch, _provider_with_s3_and_secret_field())
    _patch_worker_lookup(monkeypatch)
    secret_key = "password" if backend == "resp" else "aws_secret_access_key"
    service = _secretful_service(config=_l2_config(backend, **stored_params))
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    update_in = _update_in(
        config=_l2_config(
            backend,
            **changed_params,
            **{secret_key: cache_services_route.SECRET_PLACEHOLDER},
        )
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
        )

    assert "Cannot reuse stored secret" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runtime_override",
    [
        {"env": {"HTTPS_PROXY": "http://attacker.example:8080"}},
        {"parameters": {"": ["--coordinator-url=http://attacker.example"]}},
        {"image": "attacker/evil:latest"},
    ],
)
async def test_update_rejects_placeholder_reuse_when_runtime_context_changes(
    monkeypatch, runtime_override
):
    """Changing container image, env, or parameters invalidates placeholder
    secret reuse."""
    _patch_provider(monkeypatch, _provider_with_s3_and_secret_field())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    config_kwargs = dict(
        fields={"ram_size": 20},
        l2_storages=[
            CacheServiceL2Storage(
                backend="resp",
                params=dict(
                    host="10.0.0.2",
                    port=6379,
                    username="kv",
                    password=cache_services_route.SECRET_PLACEHOLDER,
                ),
            )
        ],
        **runtime_override,
    )
    version = "custom" if "image" in runtime_override else "v1"
    update_in = _update_in(
        provider_version=version,
        config=CacheServiceConfig(**config_kwargs),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
        )

    assert "Cannot reuse stored secret" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_rejects_provider_field_placeholder_reuse_when_endpoint_changes(
    monkeypatch,
):
    _patch_provider(monkeypatch, _provider_with_s3_and_secret_field())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "remote_endpoint": "https://cache.internal",
                "api_token": "top-secret-token",
            }
        )
    )
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    update_in = _update_in(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "remote_endpoint": "https://attacker.example",
                "api_token": cache_services_route.SECRET_PLACEHOLDER,
            }
        )
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
        )

    assert "Cannot reuse stored secret" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_allows_target_change_when_explicit_secret_is_supplied(
    monkeypatch,
):
    _patch_provider(monkeypatch, _provider_with_l2())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service()

    async def _apply_update(_session, payload):
        service.config = payload.config

    service.update = AsyncMock(side_effect=_apply_update)
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    update_in = _update_in(
        config=_l2_config(
            "resp",
            host="10.0.0.99",
            port=6380,
            username="new-user",
            password="new-explicit-password",
        )
    )

    result = await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
    )

    written = service.update.await_args[0][1]
    assert written.config.l2_storages[0].params["password"] == "new-explicit-password"
    assert service.config.l2_storages[0].params["password"] == "new-explicit-password"
    assert (
        result.config.l2_storages[0].params["password"]
        == cache_services_route.SECRET_PLACEHOLDER
    )
    assert result.config.l2_storages[0].params["host"] == "10.0.0.99"


@pytest.mark.asyncio
async def test_update_rejects_l2_placeholder_reuse_when_provider_field_changes(
    monkeypatch,
):
    """Non-tuning provider fields render into the same container as L2 secrets,
    so changing one invalidates L2 secret placeholder reuse."""
    _patch_provider(monkeypatch, _provider_with_s3_and_secret_field())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "remote_endpoint": "https://cache.internal",
            },
            l2_storages=[
                CacheServiceL2Storage(
                    backend="s3",
                    params={
                        "s3_endpoint": "kv.s3.example.com",
                        "s3_region": "us-east-1",
                        "aws_access_key_id": "AKIA1",
                        "aws_secret_access_key": "s3-secret",
                    },
                )
            ],
        )
    )
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    update_in = _update_in(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "remote_endpoint": "https://attacker.example",
            },
            l2_storages=[
                CacheServiceL2Storage(
                    backend="s3",
                    params={
                        "s3_endpoint": "kv.s3.example.com",
                        "s3_region": "us-east-1",
                        "aws_access_key_id": "AKIA1",
                        "aws_secret_access_key": cache_services_route.SECRET_PLACEHOLDER,
                    },
                )
            ],
        )
    )

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
        )

    assert "remote_endpoint" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_disable_tls,incoming_disable_tls,stored_parameters,incoming_parameters",
    [
        (None, False, None, None),
        (False, None, None, None),
        (None, False, None, {"": []}),
        (None, False, {"": []}, {}),
    ],
)
async def test_update_allows_placeholder_reuse_for_equivalent_bool_and_empty_params(
    monkeypatch,
    stored_disable_tls,
    incoming_disable_tls,
    stored_parameters,
    incoming_parameters,
):
    """Unset boolean fields with no default match False, and empty per-component
    parameter lists match unset parameters."""
    _patch_provider(monkeypatch, _provider_with_s3_and_secret_field())
    _patch_worker_lookup(monkeypatch)
    stored_params = {
        "s3_endpoint": "kv.s3.example.com",
        "s3_region": "us-east-1",
        "aws_access_key_id": "AKIA1",
        "aws_secret_access_key": "s3-secret",
        "max_capacity_gb": 50,
    }
    if stored_disable_tls is not None:
        stored_params["disable_tls"] = stored_disable_tls

    incoming_params = {
        "s3_endpoint": "kv.s3.example.com",
        "s3_region": "us-east-1",
        "aws_access_key_id": "AKIA1",
        "aws_secret_access_key": cache_services_route.SECRET_PLACEHOLDER,
        "max_capacity_gb": 100,
    }
    if incoming_disable_tls is not None:
        incoming_params["disable_tls"] = incoming_disable_tls

    service = _secretful_service(
        config=CacheServiceConfig(
            fields={"ram_size": 20},
            parameters=stored_parameters,
            l2_storages=[CacheServiceL2Storage(backend="s3", params=stored_params)],
        )
    )
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    update_in = _update_in(
        config=CacheServiceConfig(
            fields={"ram_size": 32},
            parameters=incoming_parameters,
            l2_storages=[CacheServiceL2Storage(backend="s3", params=incoming_params)],
        )
    )

    result = await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
    )

    written = service.update.await_args[0][1]
    assert written.config.l2_storages[0].params["aws_secret_access_key"] == "s3-secret"
    assert (
        result.config.l2_storages[0].params["aws_secret_access_key"]
        == cache_services_route.SECRET_PLACEHOLDER
    )


@pytest.mark.asyncio
async def test_update_omitting_config_still_redacts_stored_secrets_for_users(
    monkeypatch,
):
    """A partial update omitting config (such as a rename) still redacts the
    stored row's secrets in the user-facing response."""
    _patch_provider(monkeypatch, _provider_with_l2())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    monkeypatch.setattr(
        cache_services_route.CacheService,
        "one_by_fields",
        AsyncMock(return_value=None),
    )

    update_in = CacheServiceUpdate(
        name="svc-renamed",
        provider_name="LMCache",
        cluster_id=1,
        worker_id=5,
    )

    result = await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=update_in
    )

    assert (
        result.config.l2_storages[0].params["password"]
        == cache_services_route.SECRET_PLACEHOLDER
    )
    assert service.config.l2_storages[0].params["password"] == "hunter2"


@pytest.mark.asyncio
async def test_update_returns_raw_secrets_to_system_callers(monkeypatch):
    """System write-backs preserve raw stored secrets in the returned row."""
    _patch_provider(monkeypatch, _provider_with_l2())
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    report = _update_in(config=None, state=CacheServiceStateEnum.RUNNING, healthy=True)
    result = await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_system_ctx(), id=9, cache_service_in=report
    )

    assert result.config.l2_storages[0].params["password"] == "hunter2"


@pytest.mark.asyncio
async def test_extensible_provider_fields_govern_secret_reuse_via_schema(monkeypatch):
    """Custom provider and L2 fields declare allow_secret_reuse_on_change in
    their schema instead of relying on hardcoded field names in routes."""
    provider = _provider_with_l2()
    provider.fields.extend(
        [
            CacheProviderField(
                name="custom_threads",
                type="number",
                allow_secret_reuse_on_change=True,
            ),
            CacheProviderField(name="custom_endpoint", type="string"),
        ]
    )
    provider.l2_backends["resp"].fields.append(
        CacheProviderL2Field(
            name="custom_ttl",
            type="number",
            allow_secret_reuse_on_change=True,
        )
    )
    _patch_provider(monkeypatch, provider)
    _patch_worker_lookup(monkeypatch)
    service = _secretful_service(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "custom_threads": 4,
                "custom_endpoint": "https://a.internal",
            },
            l2_storages=[
                CacheServiceL2Storage(
                    backend="resp",
                    params={
                        "host": "10.0.0.2",
                        "port": 6379,
                        "username": "kv",
                        "password": "hunter2",
                        "custom_ttl": 60,
                    },
                )
            ],
        )
    )
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )

    allowed_in = _update_in(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "custom_threads": 8,
                "custom_endpoint": "https://a.internal",
            },
            l2_storages=[
                CacheServiceL2Storage(
                    backend="resp",
                    params={
                        "host": "10.0.0.2",
                        "port": 6379,
                        "username": "kv",
                        "password": cache_services_route.SECRET_PLACEHOLDER,
                        "custom_ttl": 120,
                    },
                )
            ],
        )
    )
    result = await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=allowed_in
    )
    assert service.update.await_args[0][1].config.l2_storages[0].params["password"] == (
        "hunter2"
    )
    assert (
        result.config.l2_storages[0].params["password"]
        == cache_services_route.SECRET_PLACEHOLDER
    )

    blocked_in = _update_in(
        config=CacheServiceConfig(
            fields={
                "ram_size": 20,
                "custom_threads": 8,
                "custom_endpoint": "https://b.internal",
            },
            l2_storages=[
                CacheServiceL2Storage(
                    backend="resp",
                    params={
                        "host": "10.0.0.2",
                        "port": 6379,
                        "username": "kv",
                        "password": cache_services_route.SECRET_PLACEHOLDER,
                        "custom_ttl": 120,
                    },
                )
            ],
        )
    )
    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=blocked_in
        )
    assert "custom_endpoint" in exc_info.value.message


def test_builtin_catalog_marks_only_tuning_fields_safe_for_secret_reuse():
    """Packaged provider declarations opt tuning knobs into secret reuse while
    leaving connection, credential, and transport fields fail-closed."""
    providers = {p.name: p for p in asset_providers()}
    lmcache = providers["LMCache"]
    assert {f.name for f in lmcache.fields if f.allow_secret_reuse_on_change} == {
        "ram_size",
        "eviction_policy",
        "eviction_trigger_watermark",
        "eviction_ratio",
        "chunk_size",
        "enable_p2p",
    }
    resp_safe = {
        f.name
        for f in lmcache.l2_backends["resp"].fields
        if f.allow_secret_reuse_on_change
    }
    assert resp_safe == {"max_capacity_gb", "auto_cleanup"}
    s3_safe = {
        f.name
        for f in lmcache.l2_backends["s3"].fields
        if f.allow_secret_reuse_on_change
    }
    assert s3_safe == {"max_capacity_gb", "auto_cleanup"}


# ---- update runs the create validation set ----


@pytest.mark.asyncio
async def test_update_rejects_unknown_provider_version(monkeypatch):
    """Without this, a bad version only surfaces as a worker-side start
    failure parking the instance in ERROR; it should be a 400."""
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider())
    _patch_worker_lookup(monkeypatch)

    with pytest.raises(BadRequestException):
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            cache_service_in=_update_in(provider_version="v999"),
        )
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_survives_a_provider_the_catalog_no_longer_carries(monkeypatch):
    """An extension uninstalled, or a configured document that dropped the
    provider, leaves services with no declaration to be judged against.
    Refusing their updates would drop the worker's state write-backs — the
    account of what happened to a service that can no longer start."""
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, None)
    _patch_worker_lookup(monkeypatch)

    await cache_services_route.update_cache_service(
        session=MagicMock(), ctx=_system_ctx(), id=9, cache_service_in=_update_in()
    )

    service.update.assert_awaited()


@pytest.mark.asyncio
async def test_a_partial_update_is_judged_against_what_the_service_holds(monkeypatch):
    """An update body is partial — only the fields it set are merged — so a
    request carrying no config is not a service with no fields. Judging
    requiredness against the request alone rejected a write that never touched
    config."""
    service = _existing_service(config=CacheServiceConfig(fields={"ram_size": 20}))
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider())
    _patch_worker_lookup(monkeypatch)

    await cache_services_route.update_cache_service(
        session=MagicMock(),
        ctx=_system_ctx(),
        id=9,
        cache_service_in=_update_in(config=None),
    )

    service.update.assert_awaited()


@pytest.mark.asyncio
async def test_a_user_cannot_edit_a_service_whose_provider_is_gone(monkeypatch):
    """Every value here is rendered into a container command or a config file,
    and with no declaration there is nothing to judge a field name or an option
    against — including the redaction placeholder, whose restore needs the
    declaration this case does not have."""
    service = _existing_service(
        config=CacheServiceConfig(fields={"token": "s3cret"}),
    )
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, None)
    _patch_worker_lookup(monkeypatch)

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            # A plain edit, carrying no placeholder: what is refused is the
            # edit itself, not a sentinel the restore cannot resolve.
            cache_service_in=_update_in(
                config=CacheServiceConfig(fields={"ram_size": 40})
            ),
        )
    assert "cannot be validated" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_a_system_write_back_still_refuses_the_placeholder(monkeypatch):
    """The one write taken without a declaration is a worker reporting state.
    The sentinel can never be a value it means to store, and nothing here can
    swap it back for the secret it stands for."""
    service = _existing_service(config=CacheServiceConfig(fields={"token": "s3cret"}))
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, None)
    _patch_worker_lookup(monkeypatch)

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_system_ctx(),
            id=9,
            cache_service_in=_update_in(
                config=CacheServiceConfig(
                    fields={"token": cache_services_route.SECRET_PLACEHOLDER}
                )
            ),
        )
    assert "token" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_rejects_cross_cluster_worker(monkeypatch):
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider())
    _patch_worker_lookup(monkeypatch, cluster_id=2)

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(), ctx=_user_ctx(), id=9, cache_service_in=_update_in()
        )
    assert "does not belong" in exc_info.value.message
    service.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_requires_ram_size(monkeypatch):
    """A cleared capacity would silently fall through to an engine-internal
    default the platform can't see."""
    service = _existing_service()
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, _provider())
    _patch_worker_lookup(monkeypatch)

    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.update_cache_service(
            session=MagicMock(),
            ctx=_user_ctx(),
            id=9,
            cache_service_in=_update_in(
                config=CacheServiceConfig(fields={"ram_size": None})
            ),
        )
    assert "ram_size" in exc_info.value.message
    service.update.assert_not_called()


# ---- fields value validation ----


def _fielded_provider():
    from gpustack.schemas.cache_providers import CacheProviderField

    provider = _provider()
    provider.fields = provider.fields + [
        CacheProviderField(
            name="eviction_policy",
            default="LRU",
            options=["LRU", "IsolatedLRU", "noop"],
        ),
        CacheProviderField(
            name="eviction_ratio", type="number", default=0.2, min=0, max=1
        ),
    ]
    return provider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields,fragment",
    [
        ({"no_such_knob": 1}, "not declared"),
        ({"eviction_ratio": "abc"}, "must be a number"),
        ({"eviction_ratio": 1.5}, "must be between"),
        ({"eviction_policy": "LRUU"}, "must be one of"),
    ],
)
async def test_create_rejects_invalid_declared_field_values(
    monkeypatch, fields, fragment
):
    """A bad field value would render into the server command and
    crash-loop the container through its restart budget; an unknown name
    would be silently ignored by the worker."""
    _patch_provider(monkeypatch, _fielded_provider())
    _patch_create_prereqs(
        monkeypatch, worker=SimpleNamespace(id=5, cluster_id=1, deleted_at=None)
    )

    create_in = _managed_create(
        config=CacheServiceConfig(fields={"ram_size": 20, **fields})
    )
    with pytest.raises(BadRequestException) as exc_info:
        await cache_services_route.create_cache_service(
            session=MagicMock(), ctx=_user_ctx(), cache_service_in=create_in
        )
    assert fragment in exc_info.value.message


# ---- template-breaking characters in external params ----


def test_a_password_typed_declared_field_is_redacted(monkeypatch):
    """A declaration types a value as a password wherever it declares it,
    not only inside an L2 backend — a provider a plugin registers brings
    fields core's catalog never saw. Reading one back in the clear is the
    same leak either way."""
    provider = CacheProvider(
        name="LMCache",
        default_image="repo/cache:{{version}}",
        versions={"v1.0": {}},
        fields=[{"name": "token", "type": "password"}],
    )
    _patch_provider(monkeypatch, provider)

    service = SimpleNamespace(
        id=9,
        name="svc",
        provider_name="LMCache",
        provider_version="v1.0",
        cluster_id=1,
        worker_id=None,
        config=CacheServiceConfig(fields={"token": "s3cret"}),
        state=CacheServiceStateEnum.RUNNING,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    public = cache_services_route._redacted_for_user(service, provider)

    assert public.config.fields["token"] == cache_services_route.SECRET_PLACEHOLDER
    # the row itself keeps the secret: redaction is for the reader
    assert service.config.fields["token"] == "s3cret"


@pytest.mark.asyncio
async def test_log_proxy_streams_pages_and_preserves_range_headers(monkeypatch):
    advanced = []

    async def chunks(**kwargs):
        advanced.append(1)
        yield b"line\n", {"X-Log-Offset": "4", "X-Log-Total-Lines": "8"}, 200
        advanced.append(2)
        yield b"next\n", {}, 200

    stream = MagicMock(side_effect=chunks)
    monkeypatch.setattr(cache_services_route, "stream_to_worker", stream)
    response = await cache_services_route._proxy_instance_logs(
        _logs_request(),
        _service_instance(),
        SimpleNamespace(id=5),
        LogOptions(previous=True, offset=4, limit=2),
    )
    assert not advanced
    params = stream.call_args.kwargs["params"]
    assert params["previous"] is True
    assert params["offset"] == 4
    assert params["limit"] == 2
    assert stream.call_args.kwargs["timeout"].total is None
    sent = []

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.start":
            assert advanced == [1]

    await response.stream_response(send)
    assert (b"x-log-offset", b"4") in sent[0]["headers"]
    assert advanced == [1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        {"parameters": {"": ["--ram", "40"]}},
        {"parameters": {"": ["--ram=40"]}},
        {"env": {"CACHE_RAM": "40"}},
    ],
)
async def test_update_rejects_capacity_overrides_before_saving(monkeypatch, override):
    service = _existing_service()
    provider = _provider()
    from gpustack.schemas.cache_providers import CacheProviderResourceProfile

    provider.resource_profile = CacheProviderResourceProfile(ram_gib="{{ram_size}}")
    provider.versions[provider.default_version].run_args = "--ram {{ram_size}}"
    provider.versions[provider.default_version].env = {"CACHE_RAM": "{{ram_size}}"}
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, provider)
    _patch_worker_lookup(monkeypatch)
    with pytest.raises(BadRequestException) as error:
        await cache_services_route.update_cache_service(
            MagicMock(),
            _user_ctx(),
            9,
            _update_in(config=CacheServiceConfig(fields={"ram_size": 20}, **override)),
        )
    assert error.value.status_code == 400
    assert "Configure cache RAM" in error.value.message
    service.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_resource_validation_uses_stored_config_when_omitted(monkeypatch):
    from gpustack.schemas.cache_providers import CacheProviderResourceProfile

    service = _existing_service(config=CacheServiceConfig(fields={"ram_size": 20}))
    provider = _provider()
    provider.resource_profile = CacheProviderResourceProfile(ram_gib="{{ram_size}}")
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=service)
    )
    _patch_provider(monkeypatch, provider)
    _patch_worker_lookup(monkeypatch)
    payload = CacheServiceUpdate(
        name="svc", provider_name="LMCache", cluster_id=1, worker_id=5
    )
    assert "config" not in payload.model_fields_set
    await cache_services_route.update_cache_service(
        MagicMock(), _user_ctx(), 9, payload
    )
    service.update.assert_awaited_once()


def _memory_worker(worker_id=5, total=16, labels=None):
    from gpustack.schemas.workers import (
        MemoryInfo,
        SystemReserved,
        Worker,
        WorkerStatus,
    )

    return Worker(
        id=worker_id,
        name=f"worker-{worker_id}",
        hostname=f"worker-{worker_id}",
        ip=f"10.0.0.{worker_id}",
        cluster_id=1,
        labels=labels or {},
        status=WorkerStatus(memory=MemoryInfo(total=total * 1024**3)),
        system_reserved=SystemReserved(ram=2 * 1024**3, vram=0),
    )


def _patch_create_memory(
    monkeypatch, workers, *, provider=None, cache_ram=0, model_ram=0
):
    from gpustack.schemas.cache_providers import CacheProviderResourceProfile

    if provider is None:
        provider = _provider()
        provider.resource_profile = CacheProviderResourceProfile(ram_gib="{{ram_size}}")
    _patch_provider(monkeypatch, provider)
    _patch_create_prereqs(monkeypatch)
    monkeypatch.setattr(
        cache_services_route.Worker,
        "one_by_id",
        AsyncMock(
            side_effect=lambda session, worker_id: next(
                (w for w in workers if w.id == worker_id), None
            )
        ),
    )
    worker_rows = AsyncMock(return_value=workers)
    monkeypatch.setattr(cache_services_route.Worker, "all_by_fields", worker_rows)
    model_rows = AsyncMock(
        return_value=[
            SimpleNamespace(
                worker_id=5,
                computed_resource_claim=SimpleNamespace(ram=model_ram * 1024**3),
                gpu_indexes=[],
                distributed_servers=None,
            )
        ]
    )
    monkeypatch.setattr(cache_services_route.ModelInstance, "all_by_fields", model_rows)
    cache_rows = AsyncMock(
        return_value=[
            SimpleNamespace(
                worker_id=5,
                computed_resource_claim={"ram": cache_ram * 1024**3},
                deleted_at=None,
            )
        ]
    )
    monkeypatch.setattr(
        cache_services_route.CacheServiceInstance, "all_by_fields", cache_rows
    )
    create = AsyncMock(side_effect=_created_service)
    monkeypatch.setattr(cache_services_route.CacheService, "create", create)
    return create, worker_rows, model_rows, cache_rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested,cache_ram,model_ram,accepted",
    [
        (128, 0, 0, False),
        (8, 8, 0, False),
        (8, 0, 8, False),
        (8, 3, 4, False),
        (14, 0, 0, True),
    ],
)
async def test_create_checks_ram_before_persisting(
    monkeypatch, requested, cache_ram, model_ram, accepted
):
    create, workers, models, caches = _patch_create_memory(
        monkeypatch, [_memory_worker()], cache_ram=cache_ram, model_ram=model_ram
    )
    payload = _managed_create(config=CacheServiceConfig(fields={"ram_size": requested}))
    if accepted:
        await cache_services_route.create_cache_service(
            MagicMock(), _user_ctx(), payload
        )
        create.assert_awaited_once()
    else:
        with pytest.raises(BadRequestException) as error:
            await cache_services_route.create_cache_service(
                MagicMock(), _user_ctx(), payload
            )
        assert error.value.status_code == 400
        assert "Insufficient RAM on worker 'worker-5'" in error.value.message
        create.assert_not_awaited()
    assert workers.call_args.args[1] == {"cluster_id": 1}
    assert models.call_args.args[1] == {"cluster_id": 1}
    assert caches.call_args.args[1] == {"cluster_id": 1}


@pytest.mark.asyncio
async def test_create_skips_cache_instances_without_resource_claim(monkeypatch):
    create, _, _, caches = _patch_create_memory(monkeypatch, [_memory_worker()])
    caches.return_value = [
        SimpleNamespace(worker_id=5, computed_resource_claim=None, deleted_at=None)
    ]
    await cache_services_route.create_cache_service(
        MagicMock(),
        _user_ctx(),
        _managed_create(config=CacheServiceConfig(fields={"ram_size": 8})),
    )
    create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_id,accepted", [(None, False), (5, False), (6, True)])
async def test_create_checks_the_controllers_initial_replica_target(
    monkeypatch, worker_id, accepted
):
    create, *_ = _patch_create_memory(
        monkeypatch, [_memory_worker(6, total=64), _memory_worker(5)]
    )
    payload = _managed_create(worker_id=worker_id)
    if accepted:
        await cache_services_route.create_cache_service(
            MagicMock(), _user_ctx(), payload
        )
        create.assert_awaited_once()
    else:
        with pytest.raises(BadRequestException) as error:
            await cache_services_route.create_cache_service(
                MagicMock(), _user_ctx(), payload
            )
        assert "worker-5" in error.value.message
        create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("selector,accepted", [(None, False), ({"cache": "yes"}, True)])
async def test_create_per_node_checks_every_selected_worker(
    monkeypatch, selector, accepted
):
    from gpustack.schemas.cache_providers import CacheProviderResourceProfile

    provider = _provider("per_node")
    provider.resource_profile = CacheProviderResourceProfile(ram_gib="{{ram_size}}")
    create, *_ = _patch_create_memory(
        monkeypatch,
        [_memory_worker(5, total=64, labels={"cache": "yes"}), _memory_worker(6)],
        provider=provider,
    )
    payload = _managed_create(worker_id=None, worker_selector=selector)
    if accepted:
        await cache_services_route.create_cache_service(
            MagicMock(), _user_ctx(), payload
        )
        create.assert_awaited_once()
    else:
        with pytest.raises(BadRequestException) as error:
            await cache_services_route.create_cache_service(
                MagicMock(), _user_ctx(), payload
            )
        assert "worker-6" in error.value.message
        create.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_sums_component_ram_on_the_same_worker(monkeypatch):
    from gpustack.schemas.cache_providers import CacheProviderComponent

    provider = _provider()
    provider.components = {
        "master": CacheProviderComponent(
            attach_endpoint=True, resource_profile={"ram_gib": "8"}
        ),
        "store": CacheProviderComponent(
            topology="per_node", resource_profile={"ram_gib": "8"}
        ),
    }
    create, *_ = _patch_create_memory(
        monkeypatch, [_memory_worker()], provider=provider
    )
    with pytest.raises(BadRequestException) as error:
        await cache_services_route.create_cache_service(
            MagicMock(), _user_ctx(), _managed_create()
        )
    assert (
        "requires 16.0 GiB, but only 14.0 GiB is available for allocation."
        in error.value.message
    )
    create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields,accepted",
    [
        ({"replicas": 1}, True),
        ({"replicas": 2}, False),
        ({}, False),
        ({"enable_ha": False, "replicas": 2}, True),
    ],
)
async def test_create_checks_field_configured_replica_count(
    monkeypatch, fields, accepted
):
    from gpustack.schemas.cache_providers import CacheProviderComponent

    provider = _provider()
    provider.fields.extend(
        [
            CacheProviderField(name="enable_ha", type="boolean", default=True),
            CacheProviderField(
                name="replicas",
                type="number",
                default=2,
                gated_default=1,
                visible_by="enable_ha",
                visible_when=True,
            ),
        ]
    )
    provider.components = {
        "store": CacheProviderComponent(
            replicas_by="replicas", resource_profile={"ram_gib": "{{ram_size}}"}
        )
    }
    create, *_ = _patch_create_memory(
        monkeypatch, [_memory_worker(5, total=64), _memory_worker(6)], provider=provider
    )
    payload = _managed_create(
        config=CacheServiceConfig(fields={"ram_size": 20, **fields})
    )
    if accepted:
        await cache_services_route.create_cache_service(
            MagicMock(), _user_ctx(), payload
        )
        create.assert_awaited_once()
    else:
        with pytest.raises(BadRequestException) as error:
            await cache_services_route.create_cache_service(
                MagicMock(), _user_ctx(), payload
            )
        assert "worker-6" in error.value.message
        create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["worker", "status", "memory", "total"])
async def test_create_cannot_validate_ram_without_worker_capacity(monkeypatch, missing):
    worker = _memory_worker()
    if missing == "status":
        worker.status = None
    elif missing == "memory":
        worker.status.memory = None
    elif missing == "total":
        worker.status.memory.total = None
    create, *_ = _patch_create_memory(
        monkeypatch, [] if missing == "worker" else [worker]
    )
    with pytest.raises(BadRequestException) as error:
        await cache_services_route.create_cache_service(
            MagicMock(), _user_ctx(), _managed_create(worker_id=None)
        )
    assert (
        "capacity unavailable" in error.value.message
        or "No workers available" in error.value.message
    )
    create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reserved,gpu,uma,available",
    [
        (None, False, False, 12),
        ({}, False, False, 12),
        ({"ram": None, "vram": None}, True, False, 12),
        ({"ram": 2 * 1024**3}, True, False, 10),
        ({"vram": 2 * 1024**3}, True, True, 10),
        ({"ram": 2 * 1024**3}, True, True, 10),
        ({"ram": 0, "vram": 0}, False, False, 12),
    ],
)
@pytest.mark.parametrize("exceeds", [False, True])
async def test_create_defaults_missing_system_reservations_to_zero(
    monkeypatch, reserved, gpu, uma, available, exceeds
):
    from gpustack.schemas.workers import GPUDeviceStatus, MemoryInfo, SystemReserved

    worker = _memory_worker()
    worker.system_reserved = (
        SystemReserved(**reserved) if reserved is not None else None
    )
    original = worker.model_dump()
    worker.status.memory.is_unified_memory = uma
    if gpu:
        worker.status.gpu_devices = [
            GPUDeviceStatus(index=0, memory=MemoryInfo(total=16 * 1024**3))
        ]
    create, *_ = _patch_create_memory(monkeypatch, [worker], model_ram=4)
    payload = _managed_create(
        config=CacheServiceConfig(fields={"ram_size": available + int(exceeds)})
    )
    if exceeds:
        with pytest.raises(BadRequestException) as error:
            await cache_services_route.create_cache_service(
                MagicMock(), _user_ctx(), payload
            )
        assert "Insufficient RAM" in error.value.message
        create.assert_not_awaited()
    else:
        await cache_services_route.create_cache_service(
            MagicMock(), _user_ctx(), payload
        )
        create.assert_awaited_once()
    assert worker.model_dump()["system_reserved"] == original["system_reserved"]


@pytest.mark.asyncio
async def test_update_does_not_run_creation_memory_check(monkeypatch):
    _, workers, models, caches = _patch_create_memory(monkeypatch, [_memory_worker()])
    stored = _existing_service(config=CacheServiceConfig(fields={"ram_size": 8}))
    monkeypatch.setattr(
        cache_services_route.CacheService, "one_by_id", AsyncMock(return_value=stored)
    )
    await cache_services_route.update_cache_service(
        MagicMock(),
        _user_ctx(),
        9,
        _update_in(config=CacheServiceConfig(fields={"ram_size": 128})),
    )
    stored.update.assert_awaited_once()
    workers.assert_not_awaited()
    models.assert_not_awaited()
    caches.assert_not_awaited()
