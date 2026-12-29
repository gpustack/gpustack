"""``gateway_plugin["gpustack-token-usage"].config`` — which request headers
are recorded as tags on usage-detail rows.

Recorded by default (the client's user agent) so an audit row answers "what
was calling us" without any configuration; the operator's list replaces the
default wholesale; an unknown field is refused rather than silently ignored,
because this is the same envelope an ai-proxy misconfiguration would ride in
on.
"""

from typing import Any, Dict, Optional

import pytest

from gpustack.config.config import Config, GatewayPluginEntry
from gpustack.gateway.utils import DEFAULT_ATTRIBUTION_HEADERS, attribution_headers

PLUGIN = "gpustack-token-usage"


def _cfg(config: Optional[Dict[str, Any]]) -> Config:
    cfg = Config(data_dir="/tmp/gpustack-test-data")
    cfg.gateway_plugin = {PLUGIN: GatewayPluginEntry(config=config)} if config else {}
    return cfg


def test_default_records_the_user_agent_under_its_own_name():
    # No ``attribute``: the plugin stores under the header's name, so the
    # row reads ``user-agent`` exactly as the request did.
    assert attribution_headers(None) == [{"header": "user-agent"}]
    assert attribution_headers(_cfg(None)) == [{"header": "user-agent"}]


def test_operator_list_replaces_the_default():
    cfg = _cfg(
        {
            "attributionHeaders": [
                {"header": "user-agent"},
                {"header": "x-app-id", "attribute": "app_id"},
            ]
        }
    )

    assert attribution_headers(cfg) == [
        {"header": "user-agent"},
        {"header": "x-app-id", "attribute": "app_id"},
    ]


def test_attribute_may_rename_the_tag():
    assert attribution_headers(
        _cfg({"attributionHeaders": [{"header": "user-agent", "attribute": "ua"}]})
    ) == [{"header": "user-agent", "attribute": "ua"}]


def test_empty_list_switches_tag_recording_off():
    assert attribution_headers(_cfg({"attributionHeaders": []})) == []


def test_a_header_that_only_names_the_caller_is_attribution():
    # Higress's consumer is ``<access key>.gpustack-<user id>``. The access
    # key is what a key is looked up by and authenticates nothing on its own
    # — the secret key does — so recording it is attribution, not a leak.
    assert attribution_headers(
        _cfg({"attributionHeaders": [{"header": "X-Mse-Consumer"}]})
    ) == [{"header": "X-Mse-Consumer"}]


def test_the_cr_meters_the_hub_and_every_provider_path():
    """The MCP paths the plugin meters come from the hub and public-path
    constants, not the plugin's own default: that default predates the hub
    moving off /mcp, so a hub-dispatched tools/call would never be metered.
    The plugin appends the segment boundary itself, so the provider prefix is
    spelled without its trailing slash."""
    from gpustack.gateway import token_usage_plugin
    from gpustack.gateway.utils import MCP_HUB_PATH, MCP_PUBLIC_PATH_PREFIX

    _, spec = token_usage_plugin(_cfg(None))
    assert spec.defaultConfig["mcp"] == {
        "enabled": True,
        "pathPrefixes": [MCP_PUBLIC_PATH_PREFIX.rstrip("/"), MCP_HUB_PATH],
    }
    assert spec.defaultConfig["mcp"]["pathPrefixes"] == ["/mcp", "/mcp-hub"]


@pytest.mark.parametrize(
    "config",
    [
        {"attributionHeaders": [{"header": "", "attribute": "a"}]},
        {"attributionHeaders": [{"header": "x-a", "attribute": "not a name"}]},
        {"attributionHeaders": [{"header": "x-a", "attribute": ""}]},
        {"attributionHeaders": [{"header": "x-a", "attribute": "a", "extra": 1}]},
        {"attributionHeaders": "user-agent"},
        {"endpoint": {"path": "/elsewhere"}},
    ],
)
def test_invalid_config_names_the_offending_field(config):
    with pytest.raises(ValueError, match=PLUGIN):
        attribution_headers(_cfg(config))


# A recorded tag is returned by the audit API and written into exports, so a
# header whose value authenticates the caller must not reach either through
# a configuration entry — whatever its case, and however it is spelled.
@pytest.mark.parametrize(
    "header",
    [
        "authorization",
        "Authorization",
        "AUTHORIZATION",
        "proxy-authorization",
        "cookie",
        " Cookie ",
        "set-cookie",
        "x-api-key",
        # ai-proxy's copy of the caller's Authorization, left on the request
        # for a fallback hop to re-authenticate with.
        "x-hi-original-auth",
        "X-HI-ORIGINAL-AUTH",
        # The gateway's own namespace: the auth token this very plugin is
        # handed, the identity ext-auth asserts once it has verified a key,
        # and anything added under it later.
        "X-GPUStack-Auth-Token",
        "x-gpustack-access-key",
        "X-GPUStack-Something-New",
    ],
)
def test_a_header_that_carries_a_credential_is_refused(header):
    with pytest.raises(ValueError, match="carries a credential"):
        attribution_headers(_cfg({"attributionHeaders": [{"header": header}]}))


def test_the_refusal_names_the_entry_and_says_why():
    # "Which field" alone does not tell an operator what to change: the
    # entry's location and the reason are both in the message.
    with pytest.raises(ValueError, match="attributionHeaders.1: .*'Cookie'"):
        attribution_headers(
            _cfg(
                {
                    "attributionHeaders": [
                        {"header": "user-agent"},
                        {"header": "Cookie"},
                    ]
                }
            )
        )


def test_every_header_the_gateway_trusts_is_in_the_refused_namespace():
    # The standard credential carriers are refused by name and GPUStack's own
    # headers by namespace. A header the gateway trusts that is spelled
    # outside that namespace would not be refused, so this fails when one is
    # added rather than letting it slip through.
    from gpustack.api import auth

    trusted = [
        value
        for name, value in vars(auth).items()
        if name.startswith("GATEWAY_") and name.endswith("_HEADER")
    ]

    assert trusted
    for header in trusted:
        assert header.lower().startswith("x-gpustack-")


def test_default_list_is_a_copy():
    # A caller mutating what it got back must not move the module default.
    attribution_headers(None)[0]["header"] = "x-other"
    assert DEFAULT_ATTRIBUTION_HEADERS[0].header == "user-agent"
