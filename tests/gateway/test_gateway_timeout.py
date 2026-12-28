from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from gpustack import envs, gateway
from gpustack.config.config import Config


@pytest.mark.parametrize(
    "proxy_timeout, log_timeout, expected",
    [
        (1800, 1800, 1800),
        (1800, 7200, 7200),
        (1800, 300, 1800),
        (1800, 0, 1800),
        (3600, 1800, 3600),
        (0, 0, 1800),
        (-1, 0, 1800),
        (0, 3600, 3600),
    ],
)
def test_desired_downstream_idle_timeout(
    monkeypatch, tmp_path, proxy_timeout, log_timeout, expected
):
    monkeypatch.setattr(envs, "PROXY_TIMEOUT", proxy_timeout)
    cfg = Config(data_dir=str(tmp_path), log_stream_timeout_seconds=log_timeout)
    assert gateway.desired_downstream_idle_timeout(cfg) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial_idle, log_timeout, expected_idle, should_replace",
    [
        (1800, 7200, 7200, True),
        (7200, 7200, 7200, False),
        (1800, 0, 1800, False),
        (None, 3600, 3600, True),
    ],
)
async def test_ensure_gateway_timeout_syncs_downstream_idle_timeout(
    monkeypatch, tmp_path, initial_idle, log_timeout, expected_idle, should_replace
):
    monkeypatch.setattr(envs, "PROXY_TIMEOUT", 1800)
    monkeypatch.setattr(envs, "PROXY_UPSTREAM_IDLE_TIMEOUT", 3)

    higress_body = {"upstream": {"idleTimeout": 3}}
    if initial_idle is not None:
        higress_body["downstream"] = {"idleTimeout": initial_idle}
    cm = SimpleNamespace(data={"higress": yaml.safe_dump(higress_body)})

    fake_core_v1 = SimpleNamespace(
        read_namespaced_config_map=AsyncMock(return_value=cm),
        replace_namespaced_config_map=AsyncMock(),
    )
    monkeypatch.setattr(
        gateway.k8s_client, "CoreV1Api", lambda api_client: fake_core_v1
    )

    cfg = Config(
        data_dir=str(tmp_path),
        gateway_namespace="higress-system",
        log_stream_timeout_seconds=log_timeout,
    )
    await gateway.ensure_gateway_timeout(cfg, api_client=object())

    if should_replace:
        fake_core_v1.replace_namespaced_config_map.assert_awaited_once()
        updated = yaml.safe_load(cm.data["higress"])
        assert updated["downstream"]["idleTimeout"] == expected_idle
        assert updated["upstream"]["idleTimeout"] == 3
    else:
        fake_core_v1.replace_namespaced_config_map.assert_not_awaited()
