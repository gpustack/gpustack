from unittest.mock import AsyncMock

import aiohttp
import pytest
from pydantic import SecretStr, ValidationError

from gpustack.api.exceptions import InvalidException
from gpustack.observability import log_query
from gpustack.schemas.system_settings import SettingUpdate
from gpustack.server.settings import observability as settings
from gpustack.server.settings import service
from gpustack.server.settings.observability import LOG_EXPORT, LOG_QUERY, TRACE_EXPORT


@pytest.mark.parametrize("spec", [TRACE_EXPORT, LOG_EXPORT, LOG_QUERY])
def test_defaults_and_unknown_fields(spec):
    assert spec.schema().enabled is False
    with pytest.raises(ValidationError):
        spec.schema(unknown_field=1)


@pytest.mark.parametrize(
    "spec, values",
    [
        (TRACE_EXPORT, {"endpoint": "https://collector:4317"}),
        (TRACE_EXPORT, {"endpoint": "collector:0"}),
        (TRACE_EXPORT, {"endpoint": "collector:65536"}),
        (TRACE_EXPORT, {"endpoint": "[::ffff:169.254.169.254]:4317"}),
        (TRACE_EXPORT, {"endpoint": "collector:4317", "tls": "false"}),
        (TRACE_EXPORT, {"endpoint": "host:123", "tls": False, "authorization": "x"}),
        (LOG_EXPORT, {"endpoint": "https://user:secret@host/path"}),
        (LOG_EXPORT, {"endpoint": "https://host/"}),
        (LOG_EXPORT, {"endpoint": "https://host/path?token=secret"}),
        (LOG_EXPORT, {"endpoint": "https://host/path", "authorization": "x\r\ny"}),
        (LOG_EXPORT, {"endpoint": "http://host/path", "authorization": "x"}),
        (LOG_EXPORT, {"endpoint": "https://host/path", "authorization": ""}),
        (LOG_QUERY, {"url": "https://host/#fragment"}),
        (LOG_QUERY, {"url": "http://127.0.0.1"}),
        (LOG_QUERY, {"url": "http://169.254.169.254"}),
        (LOG_QUERY, {"url": "http://loki", "authorization": "x"}),
        (LOG_QUERY, {"url": "https://loki", "authorization": "x\r\ny"}),
        (LOG_QUERY, {"url": "https://loki", "authorization": ""}),
        (LOG_QUERY, {"authorization": "x"}),
        (LOG_QUERY, {"url": "file:///local"}),
        (LOG_QUERY, {"enabled": True}),
        (LOG_EXPORT, {"enabled": True}),
        (TRACE_EXPORT, {"enabled": True}),
    ],
)
def test_invalid_values(spec, values):
    with pytest.raises(ValidationError) as error:
        spec.schema.model_validate(values)
    assert "secret" not in str(error.value)


@pytest.mark.parametrize(
    "spec,field,endpoint,new_endpoint",
    [
        (TRACE_EXPORT, "endpoint", "[2001:db8::1]:4317", "new:4317"),
        (LOG_EXPORT, "endpoint", "https://logs/v1/logs", "https://new/v1/logs"),
        (LOG_QUERY, "url", "https://loki/a", "https://loki/b"),
    ],
)
def test_credentials_bound_to_target(spec, field, endpoint, new_endpoint):
    current = spec.schema(**{field: endpoint}, authorization="Bearer old").model_dump()
    assert (
        service._merge(spec, current, {"enabled": True})["authorization"]
        == "Bearer old"
    )
    with pytest.raises(InvalidException):
        service._merge(spec, current, {field: new_endpoint})
    for new in ("Bearer new", None):
        candidate = service._merge(
            spec, current, {field: new_endpoint, "authorization": new}
        )
        assert candidate["authorization"] == new


@pytest.mark.asyncio
async def test_deployment_log_auth_is_write_only_and_query_independent(config):
    cfg = config.model_copy(
        update={
            "log_otlp_endpoint": "https://logs/v1/logs",
            "log_otlp_authorization": SecretStr("sensitive"),
        }
    )
    cfg._deployment_fields = frozenset({"log_otlp_endpoint", "log_otlp_authorization"})
    result = await service.get_setting(AsyncMock(), cfg, LOG_EXPORT.key)
    assert result.source == "deployment"
    assert result.secrets_set == ["authorization"]
    assert "sensitive" not in result.model_dump_json()
    assert not service._deployment_managed(cfg, LOG_QUERY)
    assert not service._deployment_managed(cfg, TRACE_EXPORT)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec,endpoint",
    [(TRACE_EXPORT, "host:4317"), (LOG_EXPORT, "https://logs/v1/logs")],
)
async def test_draft_and_save_do_not_confirm_delivery(
    monkeypatch, config, spec, endpoint
):
    send = AsyncMock()
    monkeypatch.setattr(settings, "send_batch", send)
    monkeypatch.setattr(settings, "async_check_host_addresses", AsyncMock())
    session = AsyncMock()
    session.get.return_value = None
    save = AsyncMock()
    monkeypatch.setattr(service, "save_values", save)
    body = SettingUpdate(
        expected_revision=0, changes={"endpoint": endpoint, "enabled": True}
    )
    result = await service.test_setting(session, config, spec.key, body)
    assert result.ok and "Trace ID" in result.message
    save.assert_not_awaited()
    send.assert_awaited_once()
    send.side_effect = ValueError("secret")
    failure = await service.test_setting(session, config, spec.key, body)
    assert not failure.ok and "secret" not in failure.message
    stored = await service.update_setting(session, config, spec.key, body, actor=1)
    assert stored.hint == "setup_required" and stored.revision == 1
    save.assert_awaited_once()
    assert send.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", [None, "Bearer online"])
async def test_query_probe_never_uses_deployment_credentials(
    monkeypatch, config, authorization
):
    cfg = config.model_copy(
        update={
            "log_query_authorization": SecretStr("old"),
            "log_query_ca_file": "/old",
        }
    )
    check = AsyncMock()
    read = AsyncMock(return_value=[])
    monkeypatch.setattr(log_query, "async_check_host_addresses", check)
    monkeypatch.setattr(log_query, "_read_loki_response", read)
    draft = LOG_QUERY.schema(
        url="https://loki/base/", authorization=authorization
    ).model_dump()
    result = await LOG_QUERY.test(session=None, cfg=cfg, current={}, candidate=draft)
    assert result["ok"]
    check.assert_awaited_once_with("loki", block_loopback=True)
    url, params, auth, ca = read.await_args.args
    assert url == "https://loki/base/loki/api/v1/query_range"
    assert params["limit"] == 1 and auth == authorization and ca is None
    assert cfg.log_query_authorization == SecretStr("old")
    check.side_effect = ValueError("blocked")
    failed = await LOG_QUERY.test(session=None, cfg=cfg, current={}, candidate=draft)
    assert not failed["ok"]
    read.assert_awaited_once()


@pytest.mark.asyncio
async def test_deployment_query_credential_is_write_only(config):
    cfg = config.model_copy(
        update={
            "log_query_url": "https://loki",
            "log_query_authorization": SecretStr("query-token"),
        }
    )
    cfg._deployment_fields = frozenset({"log_query_url", "log_query_authorization"})
    public = await service.get_setting(AsyncMock(), cfg, LOG_QUERY.key)
    assert public.source == "deployment" and public.secrets_set == ["authorization"]
    assert "query-token" not in public.model_dump_json()
    assert not service._deployment_managed(cfg, LOG_EXPORT)


@pytest.mark.asyncio
async def test_online_loki_rechecks_connection_addresses(monkeypatch):
    resolve = AsyncMock(
        return_value=[{"host": "10.0.0.2"}, {"host": "::ffff:169.254.169.254"}]
    )
    monkeypatch.setattr(aiohttp.resolver.ThreadedResolver, "resolve", resolve)
    with pytest.raises(ValueError):
        await log_query._OnlineResolver().resolve("loki")
