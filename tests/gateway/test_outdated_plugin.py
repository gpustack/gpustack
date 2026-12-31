"""The server says at its start when the gateway's plugins are too old for it."""

from gpustack.gateway import plugins

TOKEN_USAGE = "gpustack-token-usage"
LB = "gpustack-lb"


def _errors(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]


def test_the_lowest_versions_are_of_plugins_that_exist():
    # A name that is spelled differently would never be compared.
    assert set(plugins.MIN_PLUGIN_VERSIONS) <= {
        p.name for p in plugins.supported_plugins
    }
