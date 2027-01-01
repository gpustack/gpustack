import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpustack.schemas.config import GatewayModeEnum
from gpustack.server import server as server_module
from gpustack.server.coordinator.local import LocalCoordinator


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, runs", [(GatewayModeEnum.embedded, True), (GatewayModeEnum.disabled, False)]
)
async def test_a_single_server_keeps_the_names_of_the_upstreams_tidy(
    monkeypatch, mode, runs
):
    """Without a coordinator there is no election, and the Server leads."""
    started = []

    async def tidy(cfg):
        started.append(cfg)

    async def nothing():
        pass

    monkeypatch.setattr(server_module, "keep_upstream_names_tidy", tidy)
    monkeypatch.setattr(server_module, "engine_sleep_driver", MagicMock())
    monkeypatch.setattr(server_module, "mark_observation_start", MagicMock())
    server = MagicMock(
        _config=SimpleNamespace(gateway_mode=mode),
        _coordinator=MagicMock(spec=LocalCoordinator),
        _cleanup_ai_proxy_config=nothing,
    )
    server._start_leader_tasks = lambda: server_module.Server._start_leader_tasks(
        server
    )

    await server_module.Server._start_leader_only_tasks(server)
    await asyncio.sleep(0)

    assert bool(started) is runs
