import argparse

__all__ = ["setup_start_cmd", "setup_reload_config_cmd"]


def setup_start_cmd(subparsers: argparse._SubParsersAction) -> None:
    from .start import setup_start_cmd as setup

    setup(subparsers)


def setup_reload_config_cmd(subparsers: argparse._SubParsersAction) -> None:
    from .reload_config import setup_reload_config_cmd as setup

    setup(subparsers)
