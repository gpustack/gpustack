"""Only the SQL boundary and external services are substituted."""

import argparse
import logging
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import (
    ConflictException,
    ServiceUnavailableException,
    UnauthorizedException,
    register_handlers,
)
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.cmd import start
from gpustack.config.config import Config
from gpustack.routes.routes import management_router
from gpustack.schemas.api_keys import PermissionScope
from gpustack.schemas.principals import OrgRole, PrincipalType
from gpustack.schemas.system_settings import SystemSetting
from gpustack.server.db import get_session
from gpustack.server.settings import (
    SettingSpec,
    authentication,
    external_url,
    register_groups,
    registered_groups,
    service,
    storage,
)

BASE = "/v2/system/settings"
SECRET = "confidential-input-123"


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    count: int = Field(default=50, ge=0)
    target: str = "local"
    added: str = "new default"
    password: str | None = None


@pytest.fixture
def session():
    session = MagicMock(spec=AsyncSession)
    session.get.return_value = None
    session.execute.return_value = SimpleNamespace(rowcount=1)
    return session


@pytest.fixture
def groups(monkeypatch):
    groups = registered_groups()
    probe = SettingSpec(
        key="probe",
        schema=Probe,
        deployment_fields=("oidc_pkce",),
        from_config=lambda cfg: {"enabled": cfg.oidc_pkce},
        secret_fields=("password",),
        binding_fields=("target",),
        test=AsyncMock(return_value={"ok": True, "message": "Validated"}),
    )
    monkeypatch.setitem(groups, "probe", probe)
    monkeypatch.setattr(storage, "_deployment_key", Fernet.generate_key().decode())
    monkeypatch.delenv("GPUSTACK_SYSTEM_SETTINGS_READ_ONLY", raising=False)
    return groups


@pytest.fixture(scope="module")
def app():
    app = FastAPI()
    app.include_router(management_router)
    register_handlers(app)
    return app


@pytest.fixture
def client(app, groups, session):
    app.state.server_config = Config.model_construct()
    user = SimpleNamespace(id=29, kind=PrincipalType.USER, is_admin=True)
    app.state.user = user
    app.state.scope = PermissionScope.MANAGEMENT
    app.state.ctx = TenantContext(user, True, 23, OrgRole.OWNER)

    def authenticate(request: Request):
        if not app.state.user:
            raise UnauthorizedException()
        request.state.api_key = SimpleNamespace(scope=[app.state.scope])
        return app.state.user

    app.dependency_overrides[get_current_user] = authenticate
    app.dependency_overrides[get_tenant_context] = lambda: app.state.ctx
    app.dependency_overrides[get_session] = lambda: session
    return TestClient(app)


def _body(rev=0, **changes):
    return {"expected_revision": rev, "changes": changes}


def _row(**overrides):
    return SystemSetting(
        **{
            "key": "probe",
            "revision": 7,
            "format_version": 1,
            "value": {"enabled": True, "count": 1},
            "encrypted_secrets": None,
            "suspended": False,
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "principal, expected",
    [
        ("anonymous", 401),
        ("owner", 403),
        ("worker", 403),
        ("inference", 403),
        ("org", 403),
    ],
)
def test_access_requires_management_and_platform_admin(
    client, session, principal, expected
):
    state = client.app.state
    if principal == "anonymous":
        state.user = None
    elif principal == "worker":
        state.user.kind = PrincipalType.SYSTEM
        state.user.name = "worker"
        state.user.cluster = None
    elif principal == "inference":
        state.scope = PermissionScope.INFERENCE
    elif principal == "owner":
        state.user.is_admin = False
    else:
        state.ctx.is_platform_admin = False
    for method, suffix in (
        ("GET", ""),
        ("GET", "/probe"),
        ("PATCH", "/probe"),
        ("POST", "/probe/test"),
    ):
        response = client.request(method, BASE + suffix, json=_body(enabled=True))
        assert response.status_code == expected
    session.get.assert_not_called()


def test_default_and_extension_groups(client, session, groups):
    descriptors = client.get(BASE).json()["items"]
    assert {d["key"] for d in descriptors} == {
        "authentication",
        "trace_export",
        "log_export",
        "log_query",
        "server_external_url",
        "system_default_container_registry",
        "server_logging",
        "probe",
    }
    assert descriptors[-1] == {
        "key": "probe",
        "fields": list(Probe.model_fields),
        "supports_test": True,
    }
    for key in groups:
        view = client.get(f"{BASE}/{key}").json()
        assert view["source"] == "default"
        assert view["editable"] and not view["value"].get("enabled")
        assert view["revision"] == 0
        assert view["hint"] is None
        assert view["locked_by"] == []
        assert view["key_ready"] is True
        assert view["managed_export_enabled"] is (
            False if key in {"trace_export", "log_export"} else None
        )
        assert not {"applied_revision", "status", "message"}.intersection(view)
    session.commit.assert_not_called()
    session.add.assert_not_called()
    with pytest.raises(ValueError, match="Duplicate"):
        register_groups(groups["probe"], groups["probe"])


@pytest.fixture
def server_dns(monkeypatch):
    check = AsyncMock()
    monkeypatch.setattr(external_url, "async_check_host_addresses", check)
    return check


@pytest.mark.parametrize(
    "key, changes",
    [
        ("server_external_url", {"server_external_url": "https://stack.example"}),
        (
            "system_default_container_registry",
            {"system_default_container_registry": "hub.example/dev"},
        ),
        ("server_logging", {"log_level": "WARNING"}),
    ],
)
def test_general_groups_require_review_without_an_enable_switch(
    client, session, key, changes, server_dns
):
    path = f"{BASE}/{key}"
    session.get.return_value = _row(key=key, suspended=True, value=changes)
    view = client.get(path).json()
    assert view["value"] == changes and view["hint"] == "review_required"
    assert client.post(path + "/test", json=_body(7)).status_code == 404
    assert client.patch(path, json=_body(6, **changes)).status_code == 409
    saved = client.patch(path, json=_body(7, **changes)).json()
    assert saved["value"] == changes and saved["revision"] == 8
    assert saved["hint"] == (
        "restart_required" if key == "server_external_url" else None
    )


def test_server_url_restart_and_clear(client, session, server_dns):
    path = BASE + "/server_external_url"
    url = "https://gpu.example:8443/prefix"
    response = client.patch(
        path, json=_body(server_external_url="HTTPS://GPU.EXAMPLE:8443/prefix/")
    )
    assert response.status_code == 200
    server_dns.assert_awaited_once_with(
        "gpu.example", block_loopback=True, fail_closed_on_dns_error=False
    )
    saved = response.json()
    assert saved["hint"] == "restart_required"
    assert saved["value"] == {"server_external_url": url}
    cfg = client.app.state.server_config
    assert cfg.server_external_url is None
    session.get.return_value = session.add.call_args.args[0]
    assert client.get(path).json() == saved
    client.app.state.server_config = cfg.model_copy(update=saved["value"])
    assert client.get(path).json()["hint"] is None
    cleared = client.patch(path, json=_body(1, server_external_url=None)).json()
    assert cleared["hint"] == "restart_required"
    assert cleared["value"] == {"server_external_url": None}


@pytest.mark.parametrize(
    "url",
    [
        "http://stack.example",
        "https://localhost",
        "https://127.0.0.1:8080",
        "https://[::ffff:169.254.169.254]",
        f"https://admin:{SECRET}@stack.example",
        f"https://stack.example?secret={SECRET}",
        "https://stack.example/#settings",
        "https://bad\\name.example",
        "https://not_valid.example",
        "https://stack.example/../auth",
        'https://stack.example/path"test',
        "https://stack.example:08443/path",
        "https://stack.example/a;b/c",
        "https://stack.example/path;",
    ],
)
def test_reject_invalid_server_addresses_before_persisting(
    client, session, server_dns, url
):
    response = client.patch(
        BASE + "/server_external_url", json=_body(server_external_url=url)
    )
    assert response.status_code == 422 and SECRET not in response.text
    server_dns.assert_not_called()
    session.commit.assert_not_called()


def test_external_url_deployment_is_independent_of_other_groups(client):
    client.app.state.server_config = Config.model_construct(
        server_external_url=f"https://user:{SECRET}@stack.example"
    )
    view = client.get(BASE + "/server_external_url")
    assert SECRET not in view.text and not view.json()["editable"]
    assert view.json()["locked_by"] == ["server_external_url"]
    for key in (
        "server_logging",
        "system_default_container_registry",
        "authentication",
    ):
        assert client.get(f"{BASE}/{key}").json()["editable"]


def test_legacy_config_reports_active_settings_and_rejects_shadowed_writes(
    client, monkeypatch
):
    from gpustack.server.settings import container_registry, server_logging

    cfg = client.app.state.server_config
    monkeypatch.setattr(server_logging, "active_log_level", lambda cfg: "TRACE")
    monkeypatch.setattr(
        container_registry, "effective_registry", lambda cfg: "hub.test/team"
    )
    monkeypatch.setattr(container_registry, "has_registry_setting", lambda cfg: True)
    config = client.get("/v2/config").json()
    assert config["debug"] is True
    assert config["system_default_container_registry"] == "hub.test/team"
    assert client.get("/debug/log_level").json() == "TRACE"
    assert client.put("/debug/log_level", content="DEBUG").status_code == 409
    for update in (
        {"debug": True},
        {"system_default_container_registry": "other.test"},
    ):
        assert client.put("/v2/config", json=update).status_code == 409
    assert not cfg.debug and cfg.system_default_container_registry is None


def test_general_shows_temporary_runtime_defaults_until_saved(
    client, session, monkeypatch, caplog
):
    from gpustack.routes import config as config_route

    monkeypatch.setattr(config_route, "set_global_config", lambda cfg: None)
    caplog.set_level(logging.INFO)
    registry = "system_default_container_registry"
    changed = client.put(
        "/v2/config", json={"debug": True, registry: "mirror.test/dev"}
    )
    assert changed.status_code == 200
    logging_path = BASE + "/server_logging"
    assert client.get(logging_path).json()["value"] == {"log_level": "DEBUG"}
    view = client.get(f"{BASE}/{registry}").json()
    assert view["value"] == {registry: "mirror.test/dev"}
    assert view["editable"] and view["revision"] == 0
    assert client.put("/debug/log_level", content="WARNING").status_code == 200
    assert client.get(logging_path).json()["value"] == {"log_level": "WARNING"}
    session.commit.assert_not_called()


def test_sparse_edit_keeps_unknown_to_old_client_fields(client, session):
    session.get.return_value = _row()
    path = BASE + "/probe"
    assert client.get(path).json()["value"]["added"] == "new default"
    session.commit.assert_not_called()
    session.get.return_value = _row(value={"enabled": True, "added": "keep me"})
    response = client.patch(path, json=_body(7, enabled=False, count=0))
    assert response.status_code == 200
    assert response.json()["revision"] == 8
    statement = session.execute.call_args.args[0]
    params = statement.compile().params
    assert params["value"] == {"enabled": False, "count": 0, "added": "keep me"}
    assert params["updated_by"] == 29
    assert params["revision_1"] == 7
    assert params["key_1"] == "probe"
    session.commit.assert_awaited_once()


@pytest.mark.parametrize("kind", ["stale", "race", "duplicate", "format", "future"])
def test_cas_and_format_conflicts(client, session, kind):
    session.get.return_value = _row()
    revision = 7
    if kind == "stale":
        revision = 6
    elif kind == "race":
        session.execute.return_value.rowcount = 0
    elif kind == "duplicate":
        revision = 0
        session.get.return_value = None
        session.commit.side_effect = IntegrityError("insert", {}, Exception(SECRET))
    elif kind == "future":
        session.get.return_value.value["future"] = SECRET
    else:
        session.get.return_value.format_version = 2
    response = client.patch(BASE + "/probe", json=_body(revision, count=31))
    assert response.status_code == 409
    assert SECRET not in response.text
    if kind not in ("race", "duplicate"):
        session.execute.assert_not_called()
        session.commit.assert_not_called()


@pytest.mark.parametrize("method, suffix", [("patch", ""), ("post", "/test")])
def test_rejects_unknown_keys_and_unsafe_payloads(
    client, session, method, suffix, groups
):
    send = getattr(client, method)
    assert send(BASE + "/arbitrary" + suffix, json=_body(count=3)).status_code == 404
    for payload in (
        _body(**{SECRET: True}),
        _body(_bindings=SECRET),
        _body(count=SECRET),
        _body("9", password=SECRET),
        {**_body(), SECRET: True},
        _body(password=[SECRET]),
        _body(enabled=1, password=SECRET),
    ):
        response = send(BASE + "/probe" + suffix, json=payload)
        assert response.status_code == 422
        assert SECRET not in response.text
    groups["probe"].test.assert_not_called()
    session.commit.assert_not_called()


@pytest.mark.asyncio
async def test_merge_prepare_and_transaction_lock(client, session, groups):
    row = _row()
    row.value["_bindings"] = {"source": "original"}
    session.get.return_value = row
    events = []

    def merge(*, current, changes):
        assert current["_bindings"] == {"source": "original"}
        return {**current, **changes, "count": 100}

    async def prepare(*, session, cfg, current, candidate):
        assert current["_bindings"] == {"source": "original"}
        assert candidate["count"] == 100
        events.append("prepare")
        assert await service.lock_revision(session, "probe") == 7
        return {**candidate, "_internal": SECRET}

    groups["probe"] = replace(groups["probe"], merge=merge, prepare=prepare)
    session.rollback.side_effect = lambda: events.append("rollback")
    session.commit.side_effect = lambda: events.append("commit")
    session.exec.return_value = MagicMock()
    session.exec.return_value.one_or_none.return_value = 7
    response = client.post(BASE + "/probe/test", json=_body(7))
    assert response.json()["ok"]
    assert "FOR UPDATE" in str(session.exec.call_args.args[0])
    assert groups["probe"].test.call_args.kwargs["candidate"]["_internal"] == SECRET
    session.commit.assert_not_called()
    events.clear()
    response = client.patch(BASE + "/probe", json=_body(7, count=3))
    assert response.status_code == 200
    assert SECRET not in response.text and "_bindings" not in response.text
    assert events == ["rollback", "prepare", "commit"]
    stored = session.execute.call_args.args[0].compile().params["value"]
    assert (
        stored["_internal"] == SECRET and stored["_bindings"] == row.value["_bindings"]
    )
    session.exec.return_value.one_or_none.return_value = None
    assert await service.lock_revision(session, "probe") == 0


def test_secret_encryption_binding_rotation_and_clear(
    client, session, groups, monkeypatch
):
    path = BASE + "/probe"
    response = client.patch(path, json=_body(password=SECRET))
    assert response.status_code == 200
    assert response.json()["secrets_set"] == ["password"]
    assert SECRET not in response.text and "password" not in response.json()["value"]
    row = session.add.call_args.args[0]
    assert not row.value and SECRET not in row.encrypted_secrets
    session.get.return_value = row
    assert SECRET not in client.get(path).text
    for method, suffix in (("patch", ""), ("post", "/test")):
        assert (
            getattr(client, method)(
                path + suffix, json=_body(1, target="other")
            ).status_code
            == 422
        )
    groups["probe"].test.assert_not_called()
    assert client.post(path + "/test", json=_body(1)).json()["ok"]
    assert groups["probe"].test.call_args.kwargs["candidate"]["password"] == SECRET
    new_key = Fernet.generate_key().decode()
    monkeypatch.setattr(
        storage, "_deployment_key", f"{new_key},{storage._deployment_key}"
    )
    assert client.patch(path, json=_body(1, count=0)).status_code == 200
    data = session.execute.call_args.args[0].compile().params
    monkeypatch.setattr(storage, "_deployment_key", new_key)
    assert storage.decrypt_secrets("probe", 2, data["encrypted_secrets"]) == {
        "password": SECRET
    }
    for method in ("GET", "PATCH"):
        response = client.request(method, path, json=_body(1, count=0))
        assert response.status_code == 503
        assert response.json()["details"] == {"code": "settings_key_unavailable"}
        assert SECRET not in response.text and new_key not in response.text
    session.get.return_value = _row(**data)
    response = client.patch(path, json=_body(2, target="other", password=None))
    assert response.json()["secrets_set"] == []
    assert (
        session.execute.call_args.args[0].compile().params["encrypted_secrets"] is None
    )


@pytest.mark.parametrize("problem", ["revision", "group", "json", "fields"])
def test_decrypted_incompatible_settings_require_review(
    client, session, caplog, problem
):
    if problem == "json":
        token = storage._cipher().encrypt(b"not json").decode()
    else:
        token = storage.encrypt_secrets(
            "other" if problem == "group" else "probe",
            8 if problem == "revision" else 7,
            [SECRET] if problem == "fields" else {"password": SECRET},
        )
    session.get.return_value = _row(encrypted_secrets=token)
    response = client.get(BASE + "/probe")
    assert response.status_code == 409
    assert response.json()["message"] == storage.INCOMPATIBLE
    assert SECRET not in response.text + caplog.text
    assert token not in response.text + caplog.text


@pytest.mark.asyncio
async def test_concurrent_first_starts_preserve_deployment_identity(session):
    cfg = Config.model_construct(
        external_auth_type="CAS", cas_server_url="https://sso.test/cas"
    )
    row = _row(
        key="authentication",
        suspended=True,
        revision=1,
        value={"_deployment_bindings": authentication.deployment_binding(cfg)},
    )
    session.get.side_effect = [None, row]
    session.flush.side_effect = IntegrityError("duplicate key", {}, Exception())
    await service.suspend_deployment_settings(session, cfg)
    session.rollback.assert_awaited_once()
    assert session.get.call_args.kwargs["with_for_update"]
    assert row.value == session.add.call_args.args[0].value
    assert row.revision == 1 and row.suspended
    session.commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("locked", [None, _row(format_version=2), _row(value=[])])
async def test_incompatible_deployment_binding_rolls_back_locked_read(session, locked):
    session.get.side_effect = [_row(), locked]
    with pytest.raises(ConflictException) as error:
        await storage.suspend_rows(
            session, ["authentication"], sso_binding={"cas": {"cas_server_url": SECRET}}
        )
    assert error.value.message == storage.INCOMPATIBLE
    assert session.get.call_args.kwargs["with_for_update"]
    session.rollback.assert_awaited_once()
    session.commit.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["execute", "commit"])
async def test_suspend_failure_rolls_back_without_database_details(
    session, operation, caplog
):
    getattr(session, operation).side_effect = SQLAlchemyError(SECRET)
    with pytest.raises(ServiceUnavailableException) as error:
        await storage.suspend_rows(session, ["authentication"])
    session.rollback.assert_awaited_once()
    assert SECRET not in error.value.message + caplog.text


def test_missing_key_and_callback_errors_are_safe(
    client, monkeypatch, session, groups, caplog
):
    monkeypatch.setattr(storage, "_deployment_key", None)
    path = BASE + "/probe"
    assert client.get(path).json()["key_ready"] is False
    saved = client.patch(path, json=_body(count=0))
    assert saved.status_code == 200 and saved.json()["key_ready"] is False
    session.reset_mock()
    response = client.patch(path, json=_body(password=SECRET))
    assert response.status_code == 503 and SECRET not in response.text
    assert response.json()["details"] == {"code": "settings_key_unavailable"}
    groups["probe"].test.side_effect = RuntimeError(SECRET)
    response = client.post(path + "/test", json=_body(password=SECRET))
    assert not response.json()["ok"] and SECRET not in response.text
    groups["probe"] = replace(
        groups["probe"], prepare=AsyncMock(side_effect=ValueError(SECRET))
    )
    response = client.patch(path, json=_body(password=SECRET))
    assert response.status_code == 422 and SECRET not in response.text
    assert SECRET not in caplog.text
    session.commit.assert_not_called()


@pytest.mark.asyncio
async def test_online_and_takeover(client, session, groups):
    cfg = Config.model_construct()
    assert await service.read_online(session, cfg, "probe") is None
    row = _row(value={"enabled": False})
    session.get.return_value = row
    revision, values = await service.read_online(session, cfg, "probe")
    assert revision == 7 and values["enabled"] is False
    deployed = Config.model_construct(oidc_pkce=False)
    assert await service.read_online(session, deployed, "probe") is None
    await service.suspend_deployment_settings(session, deployed)
    statement = session.execute.call_args.args[0]
    assert "suspended IS false" in str(statement)
    assert "probe" in statement.compile().params["key_1"]
    row.value = {"enabled": True}
    row.encrypted_secrets = storage.encrypt_secrets("probe", 7, {"password": SECRET})
    row.suspended, row.revision = True, 8
    assert await service.read_online(session, cfg, "probe") is None
    view = client.get(BASE + "/probe").json()
    assert view["hint"] == "review_required"
    assert view["value"]["enabled"] is False
    assert view["revision"] == 8 and view["secrets_set"] == ["password"]
    assert client.patch(BASE + "/probe", json=_body(7, enabled=True)).status_code == 409

    async def prepare(*, current, candidate, **kwargs):
        assert current["_suspended"]
        assert "_suspended" not in candidate
        return {**candidate, "_suspended": True}

    groups["probe"] = replace(groups["probe"], prepare=prepare)
    assert client.patch(BASE + "/probe", json=_body(8, enabled=True)).status_code == 200
    assert (
        "_suspended" not in session.execute.call_args.args[0].compile().params["value"]
    )


@pytest.mark.asyncio
async def test_incompatible_or_unavailable_never_falls_back(session, groups):
    cfg = Config.model_construct()
    session.get.return_value = _row(format_version=2)
    with pytest.raises(ConflictException):
        await service.read_online(session, cfg, "probe")
    session.get.side_effect = SQLAlchemyError(SECRET)
    with pytest.raises(ServiceUnavailableException) as error:
        await service.read_online(session, cfg, "probe")
    assert SECRET not in error.value.message


def test_deployment_inputs_and_server_only_key(client, tmp_path, monkeypatch):
    key = Fernet.generate_key().decode()
    monkeypatch.setenv("GPUSTACK_SYSTEM_SETTINGS_KEY", key)
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("GPUSTACK_OIDC_USE_USERINFO", "false")
    monkeypatch.setenv("GPUSTACK_LOG_QUERY_URL", "")
    monkeypatch.setenv("GPUSTACK_SERVER_EXTERNAL_URL", "https://stack.example")
    monkeypatch.setenv("GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY", "mirror.example")
    monkeypatch.setenv("GPUSTACK_DEBUG", "false")
    monkeypatch.setattr(start, "set_global_config", lambda cfg: None)
    yaml = tmp_path / "server.yaml"
    yaml.write_text("log_otlp_endpoint: ''\noidc_pkce: false\n")
    parser = argparse.ArgumentParser()
    start.setup_start_cmd(parser.add_subparsers())
    args = parser.parse_args(
        [
            "start",
            "--data-dir",
            str(tmp_path),
            "--config-file",
            str(yaml),
            "--gateway-mode",
            "disabled",
            "--trace-otlp-endpoint",
            "custom:4317",
        ]
    )
    cfg = start.parse_args(args)
    assert "oidc_use_userinfo" in cfg._deployment_fields
    storage.load_deployment_key()
    assert "GPUSTACK_SYSTEM_SETTINGS_KEY" not in os.environ
    assert key not in cfg.model_dump_json()
    assert "_deployment_fields" not in cfg.model_dump()
    assert storage._deployment_key == key
    client.app.state.server_config = cfg
    for group in registered_groups():
        path = f"{BASE}/{group}"
        view = client.get(path).json()
        assert view["source"] == "deployment" and not view["editable"]
        assert (
            set(view["locked_by"])
            == {
                "authentication": {"oidc_pkce", "oidc_use_userinfo"},
                "probe": {"oidc_pkce"},
                "trace_export": {"trace_otlp_endpoint"},
                "log_export": {"log_otlp_endpoint"},
                "log_query": {"log_query_url"},
                "server_external_url": {"server_external_url"},
                "system_default_container_registry": {
                    "system_default_container_registry"
                },
                "server_logging": {"debug"},
            }[group]
        )
        assert view["key_ready"] and key not in str(view)
        assert client.patch(path, json=_body(enabled=True)).status_code == 409
        expected = 409 if registered_groups()[group].test else 404
        assert client.post(path + "/test", json=_body()).status_code == expected


def test_internal_tempo_only_when_chart_values_match(client):
    host = "gpu-tempo.ns.svc.cluster.local"
    cfg = Config.model_construct(
        trace_otlp_endpoint=f"{host}:4317",
        trace_ingest_url=f"https://{host}:4318/v1/traces",
        trace_otlp_tls_dir="/etc/gpustack/tempo-query-tls",
    )
    client.app.state.server_config = cfg
    path = BASE + "/trace_export"
    response = client.get(path).json()
    assert response["editable"] and not response["value"]["enabled"]
    assert response["locked_by"] == []
    cfg.trace_ingest_url = None
    assert client.get(path).json()["source"] == "deployment"
    assert client.get(BASE + "/log_export").json()["editable"]


def test_read_only_upgrade(client, monkeypatch, session):
    monkeypatch.setenv("GPUSTACK_SYSTEM_SETTINGS_READ_ONLY", "true")
    path = BASE + "/probe"
    frozen = client.get(path).json()
    assert not frozen["editable"] and not frozen["locked_by"]
    assert client.patch(path, json=_body(count=1)).status_code == 409
    monkeypatch.delenv("GPUSTACK_SYSTEM_SETTINGS_READ_ONLY")
    session.commit.assert_not_called()
    assert client.get(path).json()["editable"]
    assert client.patch(path, json=_body(count=1)).status_code == 200


@pytest.mark.parametrize(
    "key,endpoint",
    [
        ("trace_export", "collector:4317"),
        ("log_export", "https://collector/v1/logs"),
    ],
)
@pytest.mark.parametrize(
    "managed,available,hint",
    [
        (False, False, "setup_required"),
        (True, False, "forwarder_unavailable"),
        (True, True, None),
    ],
)
def test_export_hints_only_when_enabled(
    client, session, monkeypatch, key, endpoint, managed, available, hint
):
    from gpustack.observability import managed_export

    cfg = Config.model_construct(**{f"managed_{key}": managed})
    client.app.state.server_config = cfg
    bridge = MagicMock(return_value=available)
    monkeypatch.setattr(managed_export, "is_forwarder_available", bridge)
    path = f"{BASE}/{key}"
    row = _row(key=key, value={"enabled": True, "endpoint": endpoint})
    session.get.return_value = row
    view = client.get(path).json()
    assert view["hint"] == hint
    assert view["managed_export_enabled"] is managed
    if managed:
        bridge.assert_called_once_with(cfg, key)
    else:
        bridge.assert_not_called()
    bridge.reset_mock()
    row.suspended = True
    assert client.get(path).json()["hint"] == "review_required"
    row.suspended = False
    saved = client.patch(path, json=_body(7, enabled=False)).json()
    assert saved["hint"] is None
    assert saved["managed_export_enabled"] is managed
    assert saved["key_ready"] and saved["locked_by"] == []
    assert not {"status", "applied_revision", "message"}.intersection(saved)
    bridge.assert_not_called()


@pytest.mark.parametrize(
    "origin, external_url, callback, expected",
    [
        ("http://console.example", None, None, 422),
        ("https://127.0.0.1:8443", None, None, 422),
        ("https://localhost:8443", None, None, 422),
        (
            "https://console.example",
            None,
            "https://app.localhost/auth/cas/callback",
            422,
        ),
        ("https://console.example", "http://server.example", None, 422),
        ("https://console.example", None, None, 422),
        ("http://console.example", "https://server.example", None, 200),
        (
            "http://console.example",
            None,
            "https://server.example/auth/cas/callback",
            200,
        ),
    ],
)
def test_cas_probe_and_save_validate_the_effective_callback(
    client, session, monkeypatch, origin, external_url, callback, expected
):
    cfg = client.app.state.server_config
    cfg.server_external_url = external_url
    monkeypatch.setattr(authentication, "_CHECK_TARGET", AsyncMock())
    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(authentication.SSOClient, "probe_login", probe)
    session.exec.return_value = MagicMock()
    session.exec.return_value.first.return_value = None
    path = origin + BASE + "/authentication"
    body = _body(
        enabled=True,
        provider="cas",
        cas_server_url="https://idp.example/cas",
        cas_callback_url=callback,
    )
    result = client.post(path + "/test", json=body)
    assert result.status_code == expected
    assert client.patch(path, json=body).status_code == expected
    assert cfg.server_external_url == external_url
    if expected == 200:
        assert result.json()["ok"]
        assert session.add.call_args.args[0].value["cas_callback_url"] == callback
    else:
        probe.assert_not_awaited()
        session.commit.assert_not_awaited()


def test_direct_export_does_not_wait_for_managed_bridge(client):
    client.app.state.server_config = Config.model_construct(
        trace_otlp_endpoint="external:4317"
    )
    view = client.get(BASE + "/trace_export").json()
    assert view["source"] == "deployment"
    assert view["hint"] is None
    assert view["revision"] == 0


@pytest.mark.parametrize(
    "key, changes, secret",
    [
        (
            "authentication",
            {"provider": "oidc", "oidc_client_secret": SECRET},
            "oidc_client_secret",
        ),
        (
            "trace_export",
            {"endpoint": "example.test:4317", "authorization": SECRET},
            "authorization",
        ),
        (
            "log_export",
            {"endpoint": "https://example.test/v1/logs", "authorization": SECRET},
            "authorization",
        ),
        (
            "log_query",
            {"url": "https://example.test", "authorization": SECRET},
            "authorization",
        ),
    ],
)
@pytest.mark.asyncio
async def test_real_groups_share_persistence_and_internal_read(
    client, session, key, changes, secret
):
    path = f"{BASE}/{key}"
    response = client.patch(path, json=_body(**changes))
    assert response.status_code == 200
    assert SECRET not in response.text
    row = session.add.call_args.args[0]
    assert row.key == key and SECRET not in str(row.value)
    session.get.return_value = row
    assert client.get(path).json() == response.json()
    revision, values = await service.read_online(
        session, client.app.state.server_config, key
    )
    assert revision == 1 and values["enabled"] is False
    if secret:
        assert values[secret] == SECRET
        assert secret not in response.json()["value"]
        assert response.json()["secrets_set"] == [secret]
    if key == "authentication":
        switch = client.patch(path, json=_body(1, provider="cas"))
        assert switch.status_code == 200
        assert not switch.json()["secrets_set"]
        assert not any(k.startswith("oidc_") for k in switch.json()["value"])
        assert (
            session.execute.call_args.args[0].compile().params["encrypted_secrets"]
            is None
        )


def test_parser_defaults_do_not_claim_groups(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(start, "set_global_config", lambda cfg: None)
    for spec in registered_groups().values():
        for name in spec.deployment_fields:
            monkeypatch.delenv("GPUSTACK_" + name.upper(), raising=False)
    parser = argparse.ArgumentParser()
    start.setup_start_cmd(parser.add_subparsers())
    cfg = start.parse_args(
        parser.parse_args(
            ["start", "--data-dir", str(tmp_path), "--gateway-mode", "disabled"]
        )
    )
    assert not any(
        service._deployment_managed(cfg, spec) for spec in registered_groups().values()
    )
    with pytest.raises(ValueError, match="environment") as exc:
        Config(system_settings_key=SECRET)
    assert SECRET not in str(exc.value)
