"""The aggregate hub exists only where a gateway can front it."""

from unittest.mock import patch

import pytest

from gpustack.config.config import Config
from gpustack.gateway.utils import MCP_HUB_PATH
from gpustack.schemas.config import GatewayModeEnum
from gpustack.server import app as server_app


def _create_app(tmp_path, mode: GatewayModeEnum):
    cfg = Config(
        data_dir=str(tmp_path / f"data-{mode.value}"),
        disable_openapi_docs=False,
        disable_tracing=True,
        jwt_secret_key="test-secret-key-for-the-hub-route",
        gateway_mode=mode,
    )
    with (
        patch.object(server_app, "patch_docs"),
        patch.object(server_app, "_load_extension_plugins"),
    ):
        return server_app.create_app(cfg)


def _paths(app):
    return {getattr(route, "path", None) for route in app.router.routes}


@pytest.mark.parametrize(
    "mode",
    [GatewayModeEnum.auto, GatewayModeEnum.embedded],
    ids=["auto", "embedded"],
)
def test_the_hub_route_is_mounted_with_a_gateway(tmp_path, mode):
    app = _create_app(tmp_path, mode)

    assert MCP_HUB_PATH in _paths(app)
    assert "/mcp" in _paths(app)


def test_the_hub_route_is_absent_when_the_gateway_is_disabled(tmp_path):
    """Without a gateway there is no mirror route and no provider route for a
    call to be rewritten onto, so the endpoint is not mounted at all."""
    app = _create_app(tmp_path, GatewayModeEnum.disabled)
    paths = _paths(app)

    assert MCP_HUB_PATH not in paths
    assert "/mcp" in paths
