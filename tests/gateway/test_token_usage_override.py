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


def test_default_list_is_a_copy():
    # A caller mutating what it got back must not move the module default.
    attribution_headers(None)[0]["header"] = "x-other"
    assert DEFAULT_ATTRIBUTION_HEADERS[0].header == "user-agent"
