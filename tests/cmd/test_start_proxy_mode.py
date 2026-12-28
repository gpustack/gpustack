import argparse

import pytest

from gpustack.cmd.start import set_worker_options, setup_start_cmd
from gpustack.config.config import Config
from gpustack.schemas.config import ModelInstanceProxyModeEnum


def _parse(argv):
    parser = argparse.ArgumentParser()
    setup_start_cmd(parser.add_subparsers(dest="command"))
    return parser.parse_args(["start", *argv])


def test_proxy_mode_help_documents_direct_worker_and_tunnel(capsys):
    with pytest.raises(SystemExit) as exit_info:
        _parse(["--help"])
    assert exit_info.value.code == 0

    help_text = " ".join(capsys.readouterr().out.split())
    assert "--proxy-mode PROXY_MODE" in help_text
    assert (
        "direct (server connects directly), worker (via worker proxy), "
        "or tunnel (worker dials out to the server; for workers behind firewall/NAT)."
        in help_text
    )


@pytest.mark.parametrize(
    ("raw_mode", "expected"),
    [
        ("direct", ModelInstanceProxyModeEnum.DIRECT),
        ("worker", ModelInstanceProxyModeEnum.WORKER),
        ("tunnel", ModelInstanceProxyModeEnum.TUNNEL),
    ],
)
def test_proxy_mode_flag_reaches_config(tmp_path, raw_mode, expected):
    config_data = {"data_dir": str(tmp_path / "data")}
    set_worker_options(_parse(["--proxy-mode", raw_mode]), config_data)
    assert config_data["proxy_mode"] == raw_mode
    assert Config(**config_data).proxy_mode == expected
