import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from gpustack.api.exceptions import ConflictException, InvalidException
from gpustack.api.tenant import TenantContext
from gpustack.config.config import Config
from gpustack.routes import clusters, workers
from gpustack.schemas.clusters import (
    Cluster,
    ClusterCreate,
    ClusterProvider,
    WorkerPool,
)
from gpustack.schemas.config import PredefinedConfigNoDefaults
from gpustack.schemas.principals import PrincipalType
from gpustack.schemas.system_settings import SettingUpdate, SystemSetting
from gpustack.schemas.workers import Worker
from gpustack.server import db
from gpustack.server.controllers import WorkerProvisioningController
from gpustack.server.settings import service
from gpustack.server.settings.container_registry import (
    CONTAINER_REGISTRY,
    container_registry,
    effective_registry,
    has_registry_setting,
)
from gpustack.utils.config import apply_registry_override_to_image

KEY = "system_default_container_registry"
REGISTRY = "registry.lan:5000/projects/team"


def _row(revision=1, value=REGISTRY):
    return SystemSetting(
        key=KEY,
        revision=revision,
        format_version=1,
        value={KEY: value},
        suspended=False,
        encrypted_secrets=None,
    )


@pytest.fixture
def session(monkeypatch):
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.get.return_value = _row()
    monkeypatch.setattr(db, "engine", object())
    monkeypatch.setattr(db, "async_session", lambda: session)
    return session


@pytest.mark.parametrize(
    "value",
    [
        "localhost",
        "harbor:5000",
        "192.168.1.8:65535/project-x",
        "[fd00::1]:8443/parent_1/child",
        "mirror.internal",
        REGISTRY,
        None,
    ],
)
def test_registry_accepts_private_hosts_and_parent_namespaces(value):
    assert CONTAINER_REGISTRY.schema.model_validate({KEY: value}).model_dump() == {
        KEY: value
    }


@pytest.mark.parametrize(
    "value",
    [
        "https://registry.lan",
        "registry",
        "registry/team",
        "user:password@registry.lan",
        "registry.lan/?",
        "registry.lan?arg=1",
        "registry.lan#fragment",
        "registry.lan:0",
        "registry.lan:65536",
        "registry.lan:",
        "registry.lan:foo",
        "registry.lan/.",
        "registry.lan/../image",
        "registry.lan//image",
        "registry.lan/repo:tag",
        "registry.lan/a%2Fb",
        "registry.lan/r;id",
        "registry.lan/$(id)",
        "registry.lan\n",
        "registry.lan/team image",
        "a..b",
        "-a.b",
        "a.b-",
        "registry.lan\\team",
        "[::1]evil:123",
        "169.254.169.254",
        "192.168.999.10",
        "[::ffff:169.254.169.254]",
        True,
    ],
)
def test_invalid_registry_is_rejected_without_echoing_input(value):
    with pytest.raises(ValidationError) as error:
        CONTAINER_REGISTRY.schema.model_validate({KEY: value})
    assert "password" not in str(error.value)


@pytest.mark.asyncio
async def test_no_poller_without_an_initialized_database(monkeypatch, session):
    monkeypatch.setattr(db, "engine", None)
    cfg = Config.model_construct()
    async with container_registry(cfg) as reader:
        assert reader is None and not has_registry_setting(cfg)
    session.get.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment", [REGISTRY, None, "user:password@registry.lan"])
async def test_explicit_deployment_remains_read_only_and_unmodified(
    session, deployment
):
    cfg = Config.model_construct(system_default_container_registry=deployment)
    result = await service.get_setting(session, cfg, KEY)
    assert result.source == "deployment" and not result.editable
    assert result.locked_by == [KEY]
    assert result.value == {KEY: REGISTRY if deployment == REGISTRY else None}
    with pytest.raises(ConflictException):
        await service.update_setting(
            session,
            cfg,
            KEY,
            SettingUpdate(expected_revision=0, changes={KEY: None}),
            1,
        )
    async with container_registry(cfg):
        assert not has_registry_setting(cfg)
        assert effective_registry(cfg) == deployment
    session.get.assert_not_called()


@pytest.mark.asyncio
async def test_clear_suspended_registry_without_enabled(monkeypatch, session):
    cfg = Config.model_construct()
    session.get.return_value.suspended = True
    detail = await service.get_setting(session, cfg, KEY)
    assert detail.hint == "review_required"
    assert detail.value == {KEY: REGISTRY}
    save = AsyncMock()
    monkeypatch.setattr(service, "save_values", save)
    result = await service.update_setting(
        session, cfg, KEY, SettingUpdate(expected_revision=1, changes={KEY: ""}), 1
    )
    assert result.value == {KEY: None}
    save.assert_awaited_once_with(session, CONTAINER_REGISTRY, 1, {KEY: None}, 1)
    with pytest.raises(InvalidException):
        await service.update_setting(
            session,
            cfg,
            KEY,
            SettingUpdate(expected_revision=1, changes={"enabled": True}),
            1,
        )


@pytest.mark.asyncio
async def test_refresh_and_retire_registry_without_mutating_startup_config(
    session, caplog
):
    cfg = Config.model_construct()
    async with container_registry(cfg) as reader:
        assert effective_registry(cfg) == REGISTRY and has_registry_setting(cfg)
        assert effective_registry(Config.model_construct()) is None
        assert cfg.system_default_container_registry is None
        session.get.assert_awaited_once()
        session.get.return_value = _row(2, None)
        await reader.refresh(cfg)
        assert effective_registry(cfg) is None and has_registry_setting(cfg)
        session.get.return_value = _row(3)
        await reader.refresh(cfg)
        assert effective_registry(cfg) == REGISTRY
        session.get.side_effect = RuntimeError("database-password")
        await reader.refresh(cfg)
        assert effective_registry(cfg) == REGISTRY and has_registry_setting(cfg)
        assert "Cannot load settings" in caplog.text
        assert "database-password" not in caplog.text
        session.get.side_effect = None
        session.get.return_value = _row(2, "stale.lan")
        await reader.refresh(cfg)
        assert effective_registry(cfg) is None
        session.get.return_value = _row(4, "invalid.lan/../repo")
        await reader.refresh(cfg)
        assert effective_registry(cfg) is None
        session.get.return_value = _row(5)
        session.get.return_value.suspended = True
        await reader.refresh(cfg)
        assert not has_registry_setting(cfg)
        session.get.return_value = _row(6, "recovered.lan")
        await reader.refresh(cfg)
        assert effective_registry(cfg) == "recovered.lan"
    assert effective_registry(cfg) is None and not has_registry_setting(cfg)


@pytest.fixture
def server_config(monkeypatch):
    cfg = Config.model_construct(
        server_external_url="http://server.lan",
        operator_image="gpustack/operator:v1",
    )
    monkeypatch.setattr("gpustack.config.config._config", cfg)
    monkeypatch.setattr("gpustack.extension.resolve_version_info", lambda: ("v1", ""))
    monkeypatch.setattr(
        "gpustack.config.config.determine_default_registry", lambda v: v
    )
    return cfg


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [REGISTRY, None])
async def test_worker_registration_keeps_last_registry_on_timeout(
    server_config, session, value
):
    server_config.system_default_container_registry = "temporary.lan"
    cluster = Cluster(name="c", registration_token="token")
    session.get.return_value = _row(1, value)
    async with container_registry(server_config) as reader:
        session.get.side_effect = TimeoutError
        await reader.refresh(server_config)
        assert reader.revision == 1 and has_registry_setting(server_config)
        assert workers._build_worker_config_dict(cluster).get(KEY) == value
        session.get.side_effect = None
        session.get.return_value = _row(2, "recovered.lan")
        await reader.refresh(server_config)
        assert workers._build_worker_config_dict(cluster)[KEY] == "recovered.lan"
        session.get.return_value = None
        await reader.refresh(server_config)
        assert workers._build_worker_config_dict(cluster)[KEY] == "temporary.lan"


@pytest.mark.asyncio
async def test_online_clear_overrides_temporary_config_and_cancellation_releases_reader(
    server_config, session
):
    cfg = server_config
    cfg.system_default_container_registry = "temporary.lan"
    cluster = Cluster(name="c", registration_token="token")
    session.get.return_value = None
    with pytest.raises(asyncio.CancelledError):
        async with container_registry(cfg) as reader:
            assert effective_registry(cfg) == "temporary.lan"
            assert not has_registry_setting(cfg)
            session.get.return_value = _row(1, None)
            await reader.refresh(cfg)
            assert effective_registry(cfg) is None and has_registry_setting(cfg)
            assert KEY not in workers._build_worker_config_dict(cluster)
            registration = clusters.get_registration_from_cluster(Mock(), cluster)
            assert registration.image == "gpustack/gpustack:v1"
            raise asyncio.CancelledError
    assert not has_registry_setting(cfg)
    assert effective_registry(cfg) == "temporary.lan"


@pytest.mark.asyncio
async def test_cloud_provisioning_uses_online_registry(
    monkeypatch, server_config, session
):
    client = AsyncMock()
    client.construct_user_data.return_value = "#cloud-config"
    worker = Worker(
        id=1,
        name="test",
        cluster=Cluster(id=1, registration_token="token"),
        worker_pool=WorkerPool(id=1, os_image="linux", instance_type="test"),
    )
    monkeypatch.setattr(
        "gpustack.schemas.clusters.Credential.one_by_id",
        AsyncMock(return_value=SimpleNamespace(external_id=None, public_key="key")),
    )
    async with container_registry(server_config):
        await WorkerProvisioningController._create_instances(
            session, client, worker, server_config
        )
    assert client.construct_user_data.await_args.kwargs["image_name"] == (
        f"{REGISTRY}/gpustack/gpustack:v1"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cluster_registry", [None, "cluster.lan/custom"])
async def test_registry_reaches_registration_worker_images_and_manifest(
    monkeypatch, session, server_config, cluster_registry
):
    cluster = Cluster(
        id=1,
        name="c",
        provider=ClusterProvider.Kubernetes,
        registration_token="token",
        owner_principal_id=7,
        system_default_container_registry=cluster_registry,
    )
    registry = cluster_registry or REGISTRY
    monkeypatch.setattr(Cluster, "one_by_id", AsyncMock(return_value=cluster))
    principal = SimpleNamespace(id=7, kind=PrincipalType.USER, name="u")
    monkeypatch.setattr(
        clusters.Principal, "one_by_id", AsyncMock(return_value=principal)
    )
    monkeypatch.setattr(clusters, "chart_available", lambda: True)
    monkeypatch.setattr("gpustack.k8s.bootstrap.chart_digest", lambda: "digest")
    ctx = TenantContext(
        user=principal, is_platform_admin=True, current_principal_id=None, org_role=None
    )
    async with container_registry(server_config):
        clusters.check_shuihua_requirements(
            ClusterCreate(
                name="cloud", provider=ClusterProvider.Shuihua, credential_id=1
            )
        )
        registration = clusters.get_registration_from_cluster(Mock(), cluster)
        assert registration.image == f"{registry}/gpustack/gpustack:v1"
        response = await clusters.get_cluster_manifests(
            Mock(), session, ctx, 1, None, False
        )
        manifest = response.body.decode()
        assert f"{registry}/gpustack/operator:v1" in manifest
        assert f"hub: {registry.split('/')[0]}" in manifest
        config = workers._build_worker_config_dict(cluster)
        assert config[KEY] == registry
        worker = Config.model_construct(**config)
        assert (
            apply_registry_override_to_image(worker, "gpustack/runner:v1", "quay.io")
            == f"{registry}/gpustack/runner:v1"
        )
        override = "other.lan/gpustack/custom:v1"
        assert apply_registry_override_to_image(worker, override, "quay.io") == override
        cluster.worker_config = PredefinedConfigNoDefaults(image_name_override=override)
        assert clusters.get_registration_from_cluster(Mock(), cluster).image == override
        session.get.assert_awaited_once()
