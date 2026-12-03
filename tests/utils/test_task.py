import asyncio
import builtins

import pytest

from gpustack.utils.task import run_asyncio


def test_run_asyncio_uses_uvloop_when_installed():
    uvloop = pytest.importorskip("uvloop")

    async def get_loop():
        return asyncio.get_running_loop()

    loop = run_asyncio(get_loop())
    assert isinstance(loop, uvloop.Loop)


def test_run_asyncio_falls_back_to_stdlib_without_uvloop(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "uvloop":
            raise ImportError("uvloop not available")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    async def value():
        return 42

    assert run_asyncio(value()) == 42
