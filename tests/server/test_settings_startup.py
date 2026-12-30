from unittest.mock import AsyncMock, MagicMock, Mock

from aiohttp import web
from cryptography.fernet import Fernet
import pytest

from gpustack.config.config import Config, worker_trace_endpoint
from gpustack.logging import log_export_configured
from gpustack.observability import managed_export
from gpustack.server import app as server_app, server
from gpustack.schemas.system_settings import SystemSetting
from gpustack.server.settings import service, storage
from gpustack.server.settings.authentication import resolve_authentication
from gpustack.server.settings.observability import TRACE_EXPORT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields, managed",
    [
        ({"server_external_url"}, {"server_external_url"}),
        (
            {"external_auth_default_inactive", "log_query_url"},
            {"authentication", "log_query"},
        ),
        ({"log_otlp_authorization"}, {"log_export"}),
    ],
)
async def test_startup_suspends_only_deployment_managed_groups(
    monkeypatch, config, fields, managed
):
    instance = object.__new__(server.Server)
    instance._config = config.model_copy()
    instance._config._deployment_fields = frozenset(fields)
    instance._init_data = AsyncMock()
    session = AsyncMock()
    session.get.return_value = None
    context = MagicMock()
    context.__aenter__.return_value = session
    monkeypatch.setattr(server, "init_db", AsyncMock())
    monkeypatch.setattr(server, "async_session", lambda: context)
    initialize_key = AsyncMock()
    monkeypatch.setattr(server, "initialize_settings_key", initialize_key)

    async def suspend(active_session, keys, *, sso_binding):
        instance._init_data.assert_awaited_once_with(active_session)
        initialize_key.assert_awaited_once_with(active_session, instance._config)
        assert active_session is session
        assert set(keys) == managed
        assert not sso_binding

    suspend_rows = AsyncMock(side_effect=suspend)
    monkeypatch.setattr(service, "suspend_rows", suspend_rows)
    await instance._prepare_data()
    suspend_rows.assert_awaited_once()


@pytest.mark.asyncio
async def test_address_load_precedes_gateway_setup_then_cleanup_and_serving(
    monkeypatch, config, tmp_path
):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path))
    # Server.start opens a process-wide heartbeat grace window.
    monkeypatch.setattr("gpustack.utils.observation._observation_started_at", None)
    pid_file = tmp_path / "server.pid"
    address = "https://console.example:8443"
    original = config.model_copy()
    original.gateway_mode = server.GatewayModeEnum.external
    original._deployment_fields = frozenset()
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.get.return_value = SystemSetting(
        key="server_external_url",
        value={"server_external_url": address},
        revision=3,
        format_version=1,
        suspended=False,
    )
    instance = server.Server(original, Mock())
    instance._run_migrations = Mock()
    # Exercise the real data initialization sequence, including its ordering
    # relative to the first Gateway API calls.
    for name in (
        "_init_platform_principal_id",
        "_init_authenticated_principal_id",
        "_init_user",
        "_init_default_cluster",
        "_migrate_legacy_token",
        "_migrate_legacy_workers",
        "_ensure_registration_token",
        "_reconcile_lora_model_routes",
    ):
        monkeypatch.setattr(instance, name, AsyncMock())
    monkeypatch.setattr(server, "sync_builtin_request_priority_classes", AsyncMock())
    monkeypatch.setattr(server, "sync_builtin_templates_to_db", AsyncMock())
    handlers = Mock()
    monkeypatch.setattr(server, "add_signal_handlers_in_loop", handlers)
    monkeypatch.setattr(server, "init_db", AsyncMock())
    monkeypatch.setattr(server, "async_session", lambda: session)
    monkeypatch.setattr(server, "initialize_settings_key", AsyncMock())
    monkeypatch.setattr("gpustack.config.config._config", original)
    gateway = Mock()
    monkeypatch.setattr(server, "initialize_gateway", gateway)
    instance._cleanup_orphaned_gateway_data = AsyncMock(
        side_effect=lambda: gateway.assert_called_once_with(instance.config)
    )

    async def serve():
        assert pid_file.is_file()
        instance._cleanup_orphaned_gateway_data.assert_awaited_once()

    instance._serve = AsyncMock(side_effect=serve)
    await instance.start()
    from gpustack.config.config import get_global_config

    assert handlers.call_args.kwargs["on_shutdown"] == instance._graceful_shutdown
    assert not pid_file.exists()
    instance._serve.assert_awaited_once()
    assert get_global_config() is instance.config
    assert original.server_external_url is None
    assert instance.config.server_external_url == address
    assert instance.config.get_trusted_hosts() == ["console.example"]
    assert "server_external_url" not in instance.config._deployment_fields


def test_managed_receiver_preserves_tempo_and_worker_auth(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path))
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setenv("GPUSTACK_MANAGED_TRACE_EXPORT", "true")
    cfg = Config(data_dir=str(tmp_path), gateway_mode="disabled")

    assert cfg.use_builtin_tempo()
    assert cfg.effective_trace_otlp_endpoint == "127.0.0.1:14317"
    assert cfg.get_trace_ingest_url() == "https://127.0.0.1:14318/v1/traces"
    assert cfg.get_trace_query_url() == "https://127.0.0.1:3200"
    assert worker_trace_endpoint(cfg) is None
    assert not log_export_configured(cfg)
    assert not service._deployment_managed(cfg, TRACE_EXPORT)


def test_chart_receiver_does_not_take_over_the_external_destination(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "kubernetes")
    host = "platform-alloy.gpu.svc.cluster.local"
    cfg = Config(
        data_dir=str(tmp_path),
        gateway_mode="disabled",
        managed_trace_export=True,
        trace_otlp_endpoint=f"{host}:4317",
        trace_ingest_url=f"https://{host}:4318/v1/traces",
        trace_otlp_tls_dir="/etc/gpustack/alloy-tls",
        trace_query_url="https://platform-tempo.gpu.svc.cluster.local:3200",
        trace_query_tls_dir="/etc/gpustack/tempo-query-tls",
    )
    assert not service._deployment_managed(cfg, TRACE_EXPORT)
    assert cfg.effective_trace_otlp_endpoint == f"{host}:4317"
    assert worker_trace_endpoint(cfg) is None
    assert cfg.get_trace_query_url() == cfg.trace_query_url
    assert cfg.get_trace_tls_dir() != cfg.trace_query_tls_dir


@pytest.mark.parametrize(
    "conflict",
    [
        {"managed_log_export": True, "log_otlp_endpoint": "https://example.org/logs"},
        {"managed_log_export": True, "log_otlp_authorization": "credential"},
        {"managed_trace_export": True, "trace_otlp_endpoint": "example.org:4317"},
        {"managed_trace_export": True, "disable_tracing": True},
    ],
)
def test_reject_ambiguous_managed_exports(tmp_path, conflict):
    with pytest.raises(ValueError, match="managed_") as error:
        Config(data_dir=str(tmp_path), **conflict)
    assert "credential" not in str(error.value)


@pytest.mark.asyncio
async def test_log_only_bridge_follows_server_lifespan(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path))
    token = tmp_path / "logging" / "managed-token"
    token.parent.mkdir()
    token.write_text("test-bridge-token")
    cfg = Config(
        data_dir=str(tmp_path),
        gateway_mode="disabled",
        disable_tracing=True,
        managed_log_export=True,
    )
    assert log_export_configured(cfg)
    assert not cfg.log_otlp_endpoint
    assert token.read_text() not in cfg.model_dump_json()
    monkeypatch.setattr(server_app.ui, "register", lambda _: None)
    monkeypatch.setattr(server_app, "patch_docs", lambda *_: None)
    listen = Mock(return_value=Mock(start=AsyncMock()))
    monkeypatch.setattr(web, "TCPSite", listen)
    monkeypatch.setattr(managed_export, "async_session", AsyncMock)
    monkeypatch.setattr(service, "read_online", AsyncMock(return_value=None))
    app = server_app.create_app(cfg)
    async with app.router.lifespan_context(app):
        assert listen.call_args.args[1:] == ("127.0.0.1", 19318)
        assert (id(cfg), "log_export") in managed_export._active
        assert (id(cfg), "trace_export") not in managed_export._active
    assert not managed_export._active


@pytest.mark.asyncio
@pytest.mark.parametrize("suspended", [True, False, None])
async def test_frozen_startup_never_writes_shared_settings(
    monkeypatch, tmp_path, suspended
):
    monkeypatch.setenv("GPUSTACK_SYSTEM_SETTINGS_READ_ONLY", "true")
    monkeypatch.setattr(storage, "_deployment_key", Fernet.generate_key().decode())
    old = Config.model_construct(data_dir=str(tmp_path))
    new = Config.model_construct(
        data_dir=str(tmp_path),
        external_auth_type="OIDC",
        oidc_issuer="https://idp.test",
        oidc_client_id="console",
        oidc_client_secret="private-deployment-secret",
    )
    token = storage.encrypt_secrets(
        "authentication", 1, {"oidc_client_secret": "private-online-secret"}
    )
    identity = {
        "oidc_issuer": "https://idp.test",
        "oidc_client_id": "console",
        "external_auth_name": None,
        "oidc_skip_userinfo": False,
    }
    row = SystemSetting(
        key="authentication",
        revision=1,
        format_version=1,
        value={
            "enabled": True,
            "provider": "oidc",
            **identity,
            "_bindings": {"oidc": identity},
            "_openid_configuration": {"issuer": identity["oidc_issuer"]},
        },
        encrypted_secrets=token,
        suspended=suspended,
    )
    session = AsyncMock()
    session.get.return_value = row if suspended is not None else None
    instance = object.__new__(server.Server)
    instance._config = new
    instance._init_data = AsyncMock()
    context = MagicMock()
    context.__aenter__.return_value = session
    monkeypatch.setattr(server, "init_db", AsyncMock())
    monkeypatch.setattr(server, "async_session", lambda: context)
    if suspended is False:
        with pytest.raises(
            RuntimeError, match="authentication.*oidc_client_secret"
        ) as exc:
            await instance._prepare_data()
        assert "private-" not in str(exc.value) and token not in str(exc.value)
        revision, effective = await resolve_authentication(session, old)
        assert revision == 1 and effective.oidc_client_secret == "private-online-secret"
    else:
        await instance._prepare_data()
    assert (row.revision, row.suspended, row.encrypted_secrets) == (1, suspended, token)
    session.add.assert_not_called()
    session.execute.assert_not_called()
    session.commit.assert_not_called()
