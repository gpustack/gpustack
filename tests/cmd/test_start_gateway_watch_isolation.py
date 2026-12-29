"""``--gateway-watch-isolation``: the flag, its environment variable, and
that it reaches ``Config`` as the enum the gateway gate switches on."""

import argparse

import pytest

from gpustack.cmd.start import set_server_options, setup_start_cmd
from gpustack.config.config import Config
from gpustack.schemas.config import GatewayWatchIsolationEnum


def _parse(argv):
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers(dest="command"))
    return parser.parse_args(["start", *argv])


@pytest.fixture(autouse=True)
def no_ambient_env(monkeypatch):
    monkeypatch.delenv("GPUSTACK_GATEWAY_WATCH_ISOLATION", raising=False)


@pytest.mark.parametrize("mode", ["auto", "on", "off"])
def test_every_mode_is_accepted(mode):
    assert _parse(["--gateway-watch-isolation", mode]).gateway_watch_isolation == mode


def test_an_unknown_mode_is_rejected():
    with pytest.raises(SystemExit):
        _parse(["--gateway-watch-isolation", "maybe"])


def test_flag_defaults_to_auto():
    assert _parse([]).gateway_watch_isolation is None


def test_flag_default_comes_from_the_env_var(monkeypatch):
    monkeypatch.setenv("GPUSTACK_GATEWAY_WATCH_ISOLATION", "off")
    assert _parse([]).gateway_watch_isolation == "off"


def test_flag_overrides_the_env_var(monkeypatch):
    monkeypatch.setenv("GPUSTACK_GATEWAY_WATCH_ISOLATION", "off")
    assert _parse(["--gateway-watch-isolation", "on"]).gateway_watch_isolation == "on"


def test_the_config_default_is_auto(tmp_path):
    cfg = Config(data_dir=str(tmp_path / "data"))
    assert cfg.gateway_watch_isolation is GatewayWatchIsolationEnum.auto


def test_the_env_var_reaches_the_config(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_GATEWAY_WATCH_ISOLATION", "on")
    cfg = Config(data_dir=str(tmp_path / "data"))
    assert cfg.gateway_watch_isolation is GatewayWatchIsolationEnum.on


def test_an_unknown_env_value_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_GATEWAY_WATCH_ISOLATION", "maybe")
    with pytest.raises(ValueError):
        Config(data_dir=str(tmp_path / "data"))


def test_flag_reaches_the_config(tmp_path):
    config_data = {"data_dir": str(tmp_path / "data")}
    set_server_options(_parse(["--gateway-watch-isolation", "off"]), config_data)
    assert config_data["gateway_watch_isolation"] == "off"
    assert (
        Config(**config_data).gateway_watch_isolation is GatewayWatchIsolationEnum.off
    )
