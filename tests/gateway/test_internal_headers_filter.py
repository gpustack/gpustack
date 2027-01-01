import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes_asyncio.client.rest import ApiException

from gpustack import gateway
from gpustack.config.config import Config
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    INTERNAL_REQUEST_HEADERS,
    get_ingress_tracing_envoyfilter,
    get_internal_headers_envoyfilter,
)
from gpustack.gateway.utils import (
    _upstreams_ingress,
    ensure_internal_headers_filter,
    internal_headers_filter_name,
)
from gpustack.schemas.config import GatewayModeEnum
from gpustack.utils.engine_sleep import ENGINE_SLEEP_MANAGEMENT_PATHS

NAMESPACE = "higress-system"


def _filter():
    return get_internal_headers_envoyfilter(internal_headers_filter_name, NAMESPACE)


def _patch(apply_to):
    spec = _filter().model_dump(mode="json", exclude_none=True)["spec"]
    (found,) = [p for p in spec["configPatches"] if p["applyTo"] == apply_to]
    return found["patch"]


def test_the_headers_are_dropped_before_any_other_filter():
    change = _patch("HTTP_FILTER")
    assert change["operation"] == "INSERT_FIRST"
    script = change["value"]["typed_config"]["default_source_code"]["inline_string"]
    for header in (
        "x-gpustack-lb-origin",
        "x-higress-fallback-from",
        "x-higress-target-cluster",
        "x-gpustack-upstreams",
    ):
        assert f'headers:remove("{header}")' in script
    # What a redirect inside the gateway carries has to stay.
    assert 'if headers:get("x-envoy-internal-route") ~= "true" then' in script


def test_sleep_management_paths_are_rejected_before_proxy_routing():
    script = _patch("HTTP_FILTER")["value"]["typed_config"]["default_source_code"][
        "inline_string"
    ]
    assert all(f'["{path}"] = true' in script for path in ENGINE_SLEEP_MANAGEMENT_PATHS)
    assert 'if parts[1] ~= "model" or parts[2] ~= "proxy" then' in script
    assert 'local index = (parts[3] or ""):match("^%d+$") and 4 or 3' in script
    assert script.index("handle:respond") < script.index("headers:remove")


def test_engine_management_filter_only_blocks_model_proxy_paths(tmp_path):
    lua = shutil.which("lua") or shutil.which("luajit") or shutil.which("texlua")
    if lua is None:
        pytest.skip("requires a Lua interpreter to execute the Envoy filter")
    script = _patch("HTTP_FILTER")["value"]["typed_config"]["default_source_code"][
        "inline_string"
    ]
    script += """
local function check(path, expected)
  local status = nil
  local handle = {
    headers = function()
      return {
        get = function(_, name)
          if name == ":path" then return path end
        end,
        remove = function() end,
      }
    end,
    respond = function(_, headers) status = headers[":status"] end,
  }
  envoy_on_request(handle)
  assert(status == expected, path)
end

check("/sleep", nil)
check("/flush_cache?model=alias", nil)
check("/model/proxy/v1/chat/completions", nil)
check("/model/proxy/12/v1/chat/completions", nil)
check("/model/proxy/sleep", "404")
check("/model/proxy/12/flush_cache?model=alias", "404")
check("/model/proxy/12/./%73leep", "404")
check("/model/proxy/12/checkpoint/save", "404")
check("/model/proxy/12/pause", "404")
"""
    executable = tmp_path / "filter.lua"
    executable.write_text(script)
    subprocess.run([lua, str(executable)], check=True, timeout=10)


def test_no_client_can_send_the_header_of_the_route_that_names_all_upstreams():
    matcher = _upstreams_ingress("ns", set()).metadata.annotations
    prefix = "higress.io/regex-match-header-"
    headers = {k[len(prefix) :] for k in matcher if k.startswith(prefix)}
    assert headers == {"x-gpustack-upstreams"}
    assert headers <= set(INTERNAL_REQUEST_HEADERS)


@pytest.mark.parametrize(
    "envoyfilter",
    [_filter(), get_ingress_tracing_envoyfilter("traces", NAMESPACE, None)],
    ids=["internal headers", "tracing"],
)
def test_no_client_address_is_trusted(envoyfilter):
    # Envoy leaves the mark of a redirect on requests from trusted addresses,
    # and reads an empty list as "every private address". Both filters change the
    # same listener, so they have to agree whatever their order is.
    spec = envoyfilter.model_dump(mode="json", exclude_none=True)["spec"]
    (change,) = [p for p in spec["configPatches"] if p["applyTo"] == "NETWORK_FILTER"]
    hcm = change["patch"]["value"]["typed_config"]
    assert hcm["internal_address_config"]["cidr_ranges"] == [
        {"address_prefix": "192.0.2.1", "prefix_len": 32}
    ]


def _api(create_status=None, existing=None):
    error = ApiException(status=create_status) if create_status else None
    return SimpleNamespace(
        create_envoyfilter=AsyncMock(side_effect=error),
        get_envoyfilter=AsyncMock(return_value=existing),
        edit_envoyfilter=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_an_outdated_filter_is_replaced_and_a_current_one_left_alone():
    live = _filter().model_dump(mode="json", exclude_none=True)
    live["metadata"]["resourceVersion"] = "7"
    api = _api(409, live)
    await ensure_internal_headers_filter(NAMESPACE, api)
    api.edit_envoyfilter.assert_not_awaited()

    live["spec"]["configPatches"].pop()
    await ensure_internal_headers_filter(NAMESPACE, api)
    body = api.edit_envoyfilter.await_args.args[2]
    assert body.spec == _filter().spec
    assert body.metadata["resourceVersion"] == "7"


@pytest.mark.parametrize("status", [403, 404])
def test_a_gateway_without_the_filter_does_not_publish_routes(monkeypatch, status):
    api = _api(status)
    monkeypatch.setattr(gateway, "NetworkingIstioIoV1Alpha3Api", lambda client: api)
    with pytest.raises(RuntimeError, match="Failed to initialize") as error:
        _initialize(monkeypatch, GatewayModeEnum.external)
    assert internal_headers_filter_name in str(error.value.__cause__)
    api.create_envoyfilter.assert_awaited_once()
    gateway.ensure_ingress_resources.assert_not_awaited()
    gateway.ensure_wasm_plugin.assert_not_awaited()


@pytest.mark.parametrize(
    "mode",
    [GatewayModeEnum.embedded, GatewayModeEnum.external, GatewayModeEnum.incluster],
)
def test_every_gateway_gets_the_filter(monkeypatch, mode):
    ensure = AsyncMock(return_value=True)
    monkeypatch.setattr(gateway, "ensure_internal_headers_filter", ensure)
    _initialize(monkeypatch, mode)
    assert ensure.await_args.kwargs["namespace"] == NAMESPACE


def _initialize(monkeypatch, mode):
    for name in (
        "init_async_k8s_config",
        "wait_for_apiserver_ready",
        "validate_ai_statistics_plugin_content_types",
        "get_async_k8s_config",
        "ext_auth_plugin",
        "ai_statistics_plugin",
        "generic_proxy_router_plugin",
        "ai_proxy_plugin",
        "model_pre_route_plugin",
    ):
        monkeypatch.setattr(gateway, name, MagicMock(return_value=("p", MagicMock())))
    monkeypatch.setattr(gateway, "_append_route_plugin_entries", lambda *_: {})
    client = MagicMock()
    client.return_value.__aexit__.return_value = False
    monkeypatch.setattr(gateway.k8s_client, "ApiClient", client)
    for name in (
        "ensure_tls_secret",
        "ensure_mcp_resources",
        "ensure_gateway_timeout",
        "ensure_ingress_resources",
        "ensure_wasm_plugin",
    ):
        monkeypatch.setattr(gateway, name, AsyncMock())
    gateway.initialize_gateway(
        SimpleNamespace(
            gateway_mode=mode,
            gateway_namespace=NAMESPACE,
            server_role=lambda: Config.ServerRole.WORKER,
        )
    )
