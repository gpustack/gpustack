"""A plugin brings commands of its own without harming core's."""

import sys

import pytest

from gpustack import main as cli
from gpustack.extension import Plugin

ran = []


class _Plugin(Plugin):
    @classmethod
    def setup_commands(cls, subparsers) -> None:
        parser = subparsers.add_parser("greet")
        parser.add_argument("--name")
        parser.set_defaults(func=lambda args: ran.append(args.name))


class _BrokenPlugin(Plugin):
    @classmethod
    def setup_commands(cls, subparsers) -> None:
        raise RuntimeError("plugin is broken")


def _run(monkeypatch, plugins, *argv):
    ran.clear()
    monkeypatch.setattr(cli, "iter_plugin_classes", lambda: iter(plugins))
    monkeypatch.setattr(sys, "argv", ["gpustack", *argv])
    cli.main()


def test_a_plugin_s_command_runs_with_its_arguments(monkeypatch):
    _run(monkeypatch, [("p", _Plugin)], "greet", "--name", "x")
    assert ran == ["x"]


@pytest.mark.parametrize("other", [_BrokenPlugin, Plugin, object])
def test_a_plugin_without_commands_or_a_broken_one_harms_nobody(monkeypatch, other):
    _run(monkeypatch, [("other", other), ("p", _Plugin)], "greet")
    assert ran == [None]


def test_core_s_commands_stay(monkeypatch, capsys):
    _run(monkeypatch, [("broken", _BrokenPlugin)], "version")
    assert capsys.readouterr().out.strip()
