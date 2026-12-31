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


@pytest.mark.parametrize("name", ["info", "version", "start"])
def test_a_plugin_cannot_take_the_name_of_a_core_command(monkeypatch, name):
    class Taker(Plugin):
        @classmethod
        def setup_commands(cls, subparsers) -> None:
            subparsers.add_parser(name)

    _run(monkeypatch, [("taker", Taker), ("p", _Plugin)], "greet")
    assert ran == [None]


@pytest.mark.parametrize("alias", [False, True])
def test_a_name_or_alias_collision_leaves_the_core_handler_intact(
    monkeypatch, caplog, alias
):
    def setup(subparsers):
        start = subparsers.add_parser("start")
        start.set_defaults(func=lambda _: ran.append("core"))

    class Taker(Plugin):
        @classmethod
        def setup_commands(cls, subparsers):
            parser = (
                subparsers.add_parser("custom", aliases=["start"])
                if alias
                else subparsers.add_parser("start")
            )
            parser.set_defaults(func=lambda _: ran.append("plugin"))

    monkeypatch.setattr(cli, "_setup_runtime_commands", setup)
    _run(monkeypatch, [("taker", Taker)], "start")
    assert ran == ["core"]
    assert "Failed to add the commands of plugin taker" in caplog.text
