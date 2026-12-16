import argparse
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr, ValidationError

from gpustack.cmd.start import set_server_options, setup_start_cmd
from gpustack.config.config import Config
from gpustack.observability.log_query import (
    SystemLogQuery,
    build_logql,
    query_system_logs,
    redact_diagnostic_text,
)


def test_logql_treats_punctuation_as_literal():
    value = 'x" |~ ".*\\[]\ny☃'
    filters = SystemLogQuery(
        request_id=value,
        keyword=value,
        trace_id="aB01",
        worker_id=4,
        model_id=9,
        model_instance_id=12,
        severity="WARNING",
    )
    escaped = r'"x\" |~ \".*\\[]\ny☃"'
    assert build_logql(filters) == (
        '{service_name=~"higress|gpustack[.](server|worker|engine)"}'
        f" |= {escaped}"
        ' | severity_text=~"(?i)WARNING|WARN|ERROR|CRITICAL|FATAL"'
        f" | request_id={escaped}"
        ' | trace_id="ab01" | worker_id="4" | model_id="9" | model_instance_id="12"'
    )


def test_logql_selects_exact_service_and_severity():
    assert build_logql(SystemLogQuery(service="gpustack.worker", severity="ERROR")) == (
        '{service_name="gpustack.worker"} | severity_text=~"(?i)ERROR|CRITICAL|FATAL"'
    )


@pytest.mark.parametrize(
    "params",
    [
        {"query": '{service_name=~".+"}'},
        {"service": 'x"} |= "x'},
        {"severity": "DEBUG"},
        {"keyword": "x" * 121},
        {"request_id": "x" * 129},
        {"trace_id": "xyz"},
        {"trace_id": "a" * 33},
        {"worker_id": 0},
        {"model_id": -1},
        {"model_instance_id": 0},
        {"start": float("nan")},
    ],
)
def test_query_rejects_invalid_filters(params):
    with pytest.raises(ValidationError):
        SystemLogQuery(**params)


@pytest.mark.parametrize(
    "params",
    [
        {"window": "25h"},
        {"window": "4m"},
        {"window": "abc"},
        {"start": 1},
        {"start": 2, "end": 1},
        {"start": 1, "end": 86402},
    ],
)
def test_query_rejects_invalid_time_ranges(params):
    with pytest.raises(ValueError):
        SystemLogQuery(**params).time_range()


def test_query_accepts_exact_24_hour_span_and_subsecond_range(monkeypatch):
    monkeypatch.setattr(
        "gpustack.observability.log_query.time.time_ns", lambda: 86401_000_000_000
    )
    assert SystemLogQuery(window="24h").time_range() == (
        1_000_000_000,
        86401_000_000_000,
    )
    assert SystemLogQuery(start=1.25, end=1.75).time_range() == (
        1_250_000_000,
        1_750_000_000,
    )
    assert SystemLogQuery(start=1700000000.001, end=1700086400.001).time_range() == (
        1700000000_001_000_000,
        1700086400_001_000_000,
    )


@pytest.mark.parametrize(
    "params",
    [
        {"log_query_url": "ftp://loki"},
        {"log_query_url": "http:///loki"},
        {"log_query_url": "http://name:obscure-secret@loki"},
        {"log_query_url": "http://loki?tenant=x"},
        {"log_query_url": "http://loki#"},
        {"log_query_url": "http://loki", "log_query_authorization": "obscure-secret"},
        {"log_query_url": "http://loki", "log_query_ca_file": "ca.pem"},
        {"log_query_authorization": "obscure-secret"},
        {
            "log_query_url": "https://loki",
            "log_query_authorization": "obscure-secret\n",
        },
    ],
)
def test_config_rejects_invalid_queries_without_echoing_credentials(params):
    with pytest.raises(ValidationError) as exc_info:
        Config(**params)
    assert "obscure-secret" not in str(exc_info.value)


def test_config_reads_env_and_cli_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUSTACK_LOG_QUERY_URL", "https://loki/env/")
    monkeypatch.setenv("GPUSTACK_LOG_QUERY_AUTHORIZATION", "Bearer query-credential")
    monkeypatch.setenv("GPUSTACK_LOG_QUERY_CA_FILE", "/env/ca.pem")
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers())
    options = {}
    args = parser.parse_args(["start", "--log-query-url", "https://loki/cli/"])
    set_server_options(args, options)
    cfg = Config(data_dir=str(tmp_path), **options)
    assert cfg.get_log_query_url() == "https://loki/cli"
    assert cfg.log_query_ca_file == "/env/ca.pem"
    assert cfg.log_query_authorization == SecretStr("Bearer query-credential")
    assert "query-credential" not in repr(cfg)
    assert Config(data_dir=str(tmp_path)).get_log_query_url() == "https://loki/env"


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, ("https://old", "yaml-token", "/yaml.pem")),
        (
            {"URL": "https://old:443/base"},
            ("https://old:443/base", "yaml-token", "/yaml.pem"),
        ),
        ({"AUTHORIZATION": "env-token"}, ("https://old", "env-token", "/yaml.pem")),
        ({"AUTHORIZATION": "", "CA_FILE": ""}, ("https://old", None, None)),
        ({"URL": ""}, (None, None, None)),
        ({"URL": "", "AUTHORIZATION": "", "CA_FILE": ""}, (None, None, None)),
        (
            {"URL": " ", "AUTHORIZATION": "env-token", "CA_FILE": "/env.pem"},
            (None, None, None),
        ),
        (
            {"URL": "https://new", "AUTHORIZATION": "env-token", "CA_FILE": ""},
            ("https://new", "env-token", None),
        ),
    ],
)
def test_loki_settings_override_yaml_as_a_group(monkeypatch, tmp_path, env, expected):
    for name in ("URL", "AUTHORIZATION", "CA_FILE"):
        key = f"GPUSTACK_LOG_QUERY_{name}"
        monkeypatch.delenv(key, raising=False)
        if name in env:
            monkeypatch.setenv(key, env[name])
    options = {
        "log_query_url": "https://old",
        "log_query_authorization": "yaml-token",
        "log_query_ca_file": "/yaml.pem",
    }
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers())
    set_server_options(parser.parse_args(["start"]), options)
    cfg = Config(data_dir=str(tmp_path), **options)
    url, token, ca = expected
    assert cfg.log_query_url == url
    assert cfg.log_query_authorization == (SecretStr(token) if token else None)
    assert cfg.log_query_ca_file == ca


@pytest.mark.parametrize(
    "yaml_fields,env_fields,cli_fields,expected",
    [
        (
            {
                "url": "https://old",
                "authorization": "yaml-token",
                "ca_file": "/yaml.pem",
            },
            {"url": "https://new"},
            {"url": "https://old:443/cli"},
            ("https://old:443/cli", "yaml-token", "/yaml.pem"),
        ),
        (
            {
                "url": "https://old",
                "authorization": "yaml-token",
                "ca_file": "/yaml.pem",
            },
            {"url": "https://new"},
            {"url": "https://new", "authorization": "cli-token", "ca_file": "/cli.pem"},
            ("https://new", "cli-token", "/cli.pem"),
        ),
        (
            {
                "url": "https://old",
                "authorization": "yaml-token",
                "ca_file": "/yaml.pem",
            },
            {"url": "https://new"},
            {"authorization": "", "ca_file": ""},
            ("https://new", None, None),
        ),
        (
            {
                "url": "https://old",
                "authorization": "yaml-token",
                "ca_file": "/yaml.pem",
            },
            {"url": "https://new"},
            {"url": ""},
            (None, None, None),
        ),
        (
            {
                "url": "https://old",
                "authorization": "yaml-token",
                "ca_file": "/yaml.pem",
            },
            {"url": "https://new"},
            {"authorization": "cli-token"},
            "log_query_ca_file",
        ),
        (
            {"url": "https://old", "authorization": "yaml-token"},
            {"url": "https://new", "authorization": "env-token"},
            {"url": "https://old"},
            "log_query_authorization",
        ),
        (
            {"url": "https://old", "authorization": "yaml-token"},
            {"url": "https://new", "authorization": "env-token"},
            {"url": "https://other"},
            "log_query_authorization",
        ),
        (
            {"url": "https://old", "authorization": "yaml-token"},
            {"authorization": "env-token"},
            {"url": "https://new"},
            "log_query_authorization",
        ),
        (
            {
                "url": "https://old",
                "authorization": "yaml-token",
                "ca_file": "/yaml.pem",
            },
            {"url": " ", "authorization": "env-token", "ca_file": "/env.pem"},
            {"url": "https://new"},
            ("https://new", None, None),
        ),
        (
            {"url": "", "authorization": "yaml-token", "ca_file": "/yaml.pem"},
            {"url": "https://new"},
            {},
            ("https://new", None, None),
        ),
    ],
)
def test_loki_resolves_three_layer_credential_origins(
    monkeypatch, tmp_path, yaml_fields, env_fields, cli_fields, expected
):
    for field in ("url", "authorization", "ca_file"):
        key = f"GPUSTACK_LOG_QUERY_{field.upper()}"
        monkeypatch.delenv(key, raising=False)
        if field in env_fields:
            monkeypatch.setenv(key.lower(), env_fields[field])
    options = {f"log_query_{key}": value for key, value in yaml_fields.items()}
    argv = ["start"]
    for key in ("url", "ca_file"):
        if key in cli_fields:
            argv.extend([f"--log-query-{key.replace('_', '-')}", cli_fields[key]])
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers())
    args = parser.parse_args(argv)
    if "authorization" in cli_fields:
        args.log_query_authorization = cli_fields["authorization"]

    if isinstance(expected, str):
        with pytest.raises(ValueError) as exc:
            set_server_options(args, options)
        assert (
            str(exc.value) == f"Set or clear {expected} when changing the Loki origin"
        )
        return

    set_server_options(args, options)
    cfg = Config(data_dir=str(tmp_path), **options)
    url, token, ca = expected
    assert cfg.log_query_url == url
    assert cfg.log_query_authorization == (SecretStr(token) if token else None)
    assert cfg.log_query_ca_file == ca


@pytest.mark.parametrize("url", ["https://new", "https://old:8443", "http://old"])
@pytest.mark.parametrize("source", ["yaml", "env"])
def test_loki_rejects_credential_reuse_across_origins(monkeypatch, url, source):
    options = {}
    if source == "yaml":
        options.update(
            log_query_url="https://old", log_query_authorization="yaml-token"
        )
        monkeypatch.setenv("GPUSTACK_LOG_QUERY_URL", url)
        argv = ["start"]
    else:
        monkeypatch.setenv("GPUSTACK_LOG_QUERY_URL", "https://old")
        monkeypatch.setenv("GPUSTACK_LOG_QUERY_AUTHORIZATION", "env-token")
        argv = ["start", "--log-query-url", url]
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers())
    with pytest.raises(ValueError, match="log_query_authorization") as exc:
        set_server_options(parser.parse_args(argv), options)
    assert "token" not in str(exc.value)


def test_loki_origin_check_includes_case_insensitive_settings(monkeypatch):
    monkeypatch.setenv("gpustack_log_query_url", "https://old")
    monkeypatch.setenv("gpustack_log_query_authorization", "env-token")
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers())
    args = parser.parse_args(["start", "--log-query-url", "https://new"])
    with pytest.raises(ValueError, match="log_query_authorization"):
        set_server_options(args, {})


def test_loki_requires_explicit_ca_override_when_changing_origin(monkeypatch):
    options = {"log_query_url": "https://old", "log_query_ca_file": "/yaml.pem"}
    monkeypatch.setenv("GPUSTACK_LOG_QUERY_URL", "https://new")
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers())
    with pytest.raises(ValueError, match="log_query_ca_file"):
        set_server_options(parser.parse_args(["start"]), options)


@pytest.fixture
def client(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(
        "gpustack.observability.log_query.aiohttp.ClientSession", constructor
    )
    session = constructor.return_value.__aenter__.return_value
    session.get = MagicMock()
    response = session.get.return_value.__aenter__.return_value
    response.status = 200
    response.content.iter_chunked = MagicMock()
    return SimpleNamespace(constructor=constructor, get=session.get, response=response)


async def _chunks(*chunks):
    for chunk in chunks:
        yield chunk


def _response(*streams):
    return json.dumps(
        {"status": "success", "data": {"resultType": "streams", "result": streams}}
    ).encode()


@pytest.mark.asyncio
async def test_query_parses_metadata_and_enforces_http_bounds(
    client, config, monkeypatch
):
    client.response.content.iter_chunked.return_value = _chunks(
        _response(
            {
                "stream": {"service_name": "gpustack.server", "severity_text": "INFO"},
                "values": [["1000000000", "older"]],
            },
            {
                "stream": {
                    "service_name": "gpustack.worker",
                    "logger": "gpustack.worker.worker",
                    "authorization": "must-not-appear",
                },
                "values": [
                    ["2000000001", "latest", {"severity_text": "ERROR", "worker_id": 7}]
                ],
            },
        )
    )
    tls = object()
    ssl_context = MagicMock(return_value=tls)
    monkeypatch.setattr(
        "gpustack.observability.log_query.ssl.create_default_context", ssl_context
    )
    cfg = config.model_copy(
        update={
            "log_query_url": "https://loki/base",
            "log_query_authorization": SecretStr("Bearer query-secret"),
            "log_query_ca_file": "/query-ca.pem",
        }
    )
    result = await query_system_logs(cfg, SystemLogQuery(limit=1000))
    assert result.available and not result.truncated
    assert result.window == "15m"
    assert [entry.message for entry in result.entries] == ["latest", "older"]
    assert result.entries[0].timestamp_ns == 2000000001
    assert result.entries[0].timestamp.isoformat() == "1970-01-01T00:00:02+00:00"
    assert result.entries[0].severity == "ERROR"
    assert result.entries[0].attributes == {
        "logger": "gpustack.worker.worker",
        "worker_id": "7",
    }
    assert client.constructor.call_args.kwargs["timeout"].total == 5
    assert client.get.call_args.args == ("https://loki/base/loki/api/v1/query_range",)
    options = client.get.call_args.kwargs
    assert options["params"]["limit"] == 100
    assert options["params"]["direction"] == "backward"
    assert options["allow_redirects"] is False
    assert options["ssl"] is tls
    assert options["headers"]["Authorization"] == "Bearer query-secret"
    ssl_context.assert_called_once_with(cafile="/query-ca.pem")


@pytest.mark.asyncio
async def test_query_redacts_credentials_in_log_entries(client, config):
    client.response.content.iter_chunked.return_value = _chunks(
        _response(
            {
                "stream": {"service_name": "gpustack.server", "request_id": "req-42"},
                "values": [
                    [
                        "1000000000",
                        'Login failed password="private value" '
                        'Authorization: Bearer private-key',
                        {"logger": "client token=private-token"},
                    ]
                ],
            }
        )
    )
    cfg = config.model_copy(update={"log_query_url": "http://loki"})
    result = await query_system_logs(cfg, SystemLogQuery())
    (entry,) = result.entries
    assert "private" not in result.model_dump_json()
    assert entry.message == "Login failed [redacted] [redacted]"
    assert entry.attributes == {"request_id": "req-42", "logger": "client [redacted]"}


@pytest.mark.asyncio
async def test_query_preserves_http_and_runtime_attributes_with_redaction(
    client, config
):
    client.response.content.iter_chunked.return_value = _chunks(
        _response(
            {
                "stream": {
                    "service_name": "higress",
                    "method": "GET",
                    "path": "/v2/models/5",
                    "response_code": "401",
                    "response_flags": "-",
                    "duration": "2",
                    "upstream_cluster": "outbound|80||gpustack.static",
                    "upstream_host": "127.0.0.1:30080",
                    "request_id": "req-9",
                    "trace_id": "5630e602b8138982b369228addf90974",
                    "authorization": "Bearer must-not-leak",
                },
                "values": [["1000000000", "Higress access log"]],
            }
        )
    )
    cfg = config.model_copy(update={"log_query_url": "http://loki"})
    result = await query_system_logs(cfg, SystemLogQuery(service="higress"))
    (entry,) = result.entries
    assert entry.attributes == {
        "request_id": "req-9",
        "trace_id": "5630e602b8138982b369228addf90974",
        "method": "GET",
        "path": "/v2/models/5",
        "response_code": "401",
        "response_flags": "-",
        "duration": "2",
        "upstream_cluster": "outbound|80||gpustack.static",
        "upstream_host": "127.0.0.1:30080",
    }


@pytest.mark.asyncio
async def test_query_clamps_limit_and_indicates_limit_reached(client, config):
    client.response.content.iter_chunked.return_value = _chunks(
        _response(
            {
                "stream": {"service_name": "gpustack.server"},
                "values": [["1000000000", "hit"]],
            }
        )
    )
    cfg = config.model_copy(update={"log_query_url": "http://loki"})
    result = await query_system_logs(cfg, SystemLogQuery(start=1, end=2, limit=0))
    assert result.available and result.truncated
    assert result.window is None
    assert len(result.entries) == 1
    assert client.get.call_args.kwargs["params"]["limit"] == 1


@pytest.mark.parametrize("mode", ["timeout", "oversize", "redirect", "invalid"])
@pytest.mark.asyncio
async def test_query_failures_return_generic_unavailable(client, config, mode, caplog):
    cfg = config.model_copy(update={"log_query_url": "http://loki"})
    if mode == "timeout":
        client.get.return_value.__aenter__ = AsyncMock(
            side_effect=TimeoutError("do not echo Loki errors")
        )
    elif mode == "oversize":
        client.response.content.iter_chunked.return_value = _chunks(
            b"x" * (2 * 1024 * 1024), b"y"
        )
    elif mode == "redirect":
        client.response.status = 302
    else:
        client.response.content.iter_chunked.return_value = _chunks(b"not Loki data")

    result = await query_system_logs(cfg, SystemLogQuery())
    assert not result.available
    assert result.reason == "log_query_unavailable"
    assert result.entries == []
    assert "Loki query failed" in caplog.text
    assert "do not echo" not in caplog.text
    assert "http://loki" not in caplog.text


@pytest.mark.asyncio
async def test_query_skips_streams_without_service_identity(client, config):
    client.response.content.iter_chunked.return_value = _chunks(
        _response(
            {"stream": {}, "values": [["1", "not attributed"]]},
            {"stream": {"service_name": "higress"}, "values": [["2", "valid"]]},
        )
    )
    cfg = config.model_copy(update={"log_query_url": "http://loki"})
    result = await query_system_logs(cfg, SystemLogQuery())
    assert result.available
    assert [entry.message for entry in result.entries] == ["valid"]


@pytest.mark.parametrize(
    "value",
    [
        "gpustack_session=private-value",
        "gpustack_oidc_id_token=private-value",
        "https://private-value@host/path",
        "https://user:private-value:part@host/path",
        "Authorization: Basic private-value",
        "ghp_private-value",
        "github_pat_private-value",
        "xoxb-private-value",
    ],
)
def test_log_credentials_are_hidden_without_masking_normal_settings(value):
    line = f"INFO --max-tokens=100 {value} done"
    masked = redact_diagnostic_text(line)
    assert "private-value" not in masked
    assert masked.startswith("INFO --max-tokens=100 ")
    assert masked.endswith(" done")
