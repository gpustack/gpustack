import argparse

import pytest

from gpustack.cmd.start import set_worker_options, setup_start_cmd
from gpustack.config.config import Config
from gpustack.schemas.config import ModelInstanceProxyModeEnum


def _parse(argv):
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers(dest="command"))
    return parser.parse_args(["start", *argv])


_PROXY_MODES = [
    mode.value
    for mode in ModelInstanceProxyModeEnum
    if mode is not ModelInstanceProxyModeEnum.DELEGATED
]


@pytest.mark.parametrize("mode", _PROXY_MODES)
def test_flag_help_lists_every_supported_mode(mode, capsys):
    """The help text is the only place a user discovers which values the flag
    takes, so every mode a worker can actually run in has to be named there."""
    with pytest.raises(SystemExit) as exit_info:
        _parse(["--help"])
    assert exit_info.value.code == 0
    # The usage line mentions the flag too, so read the option's own entry.
    option_help = " ".join(capsys.readouterr().out.split()).rsplit(
        "--proxy-mode PROXY_MODE", 1
    )[1]
    assert mode in option_help


@pytest.mark.parametrize("mode", _PROXY_MODES)
def test_flag_reaches_the_config(tmp_path, mode):
    config_data = {"data_dir": str(tmp_path / "data")}
    set_worker_options(_parse(["--proxy-mode", mode]), config_data)
    assert Config(**config_data).proxy_mode == mode
