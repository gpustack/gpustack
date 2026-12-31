"""Unit tests for deterministic AST performance guardrails in hack/check_perf_guardrails.py."""

import pytest

from hack import check_perf_guardrails


@pytest.mark.parametrize(
    "rel_path,source,expected_rule",
    [
        (
            "gpustack/routes/clusters.py",
            "from sqlmodel.ext.asyncio.session import AsyncSession\n"
            "async def handler(session: AsyncSession):\n"
            "    async with async_session() as s2:\n"
            "        return s2\n",
            "PERF-001",
        ),
        (
            "gpustack/routes/clusters.py",
            "async def handler(session: SessionDep):\n"
            "    async with get_async_session() as s2:\n"
            "        return s2\n",
            "PERF-001",
        ),
        (
            "gpustack/server/loader.py",
            "from typing import Optional\n"
            "async def loader(session: Optional[AsyncSession] = None):\n"
            "    async with async_session() as s2:\n"
            "        return s2\n",
            "PERF-001",
        ),
        (
            "gpustack/routes/workers.py",
            "async def list_all(session):\n" "    return await Worker.all(session)\n",
            "PERF-002",
        ),
        (
            "gpustack/scheduler/scheduler.py",
            "import time\n" "async def schedule():\n" "    time.sleep(1)\n",
            "PERF-003",
        ),
        (
            "gpustack/server/controllers.py",
            "from time import sleep as snooze\n"
            "async def loop():\n"
            "    snooze(0.5)\n",
            "PERF-003",
        ),
        (
            "gpustack/routes/models.py",
            "import requests\n"
            "async def fetch():\n"
            "    return requests.get('http://example.com')\n",
            "PERF-003",
        ),
        (
            "gpustack/server/probe.py",
            "import subprocess\n"
            "async def check():\n"
            "    return subprocess.run(['echo', 'ok'])\n",
            "PERF-003",
        ),
        (
            "gpustack/server/probe.py",
            "import urllib.request\n"
            "async def check():\n"
            "    return urllib.request.urlopen('http://example.com')\n",
            "PERF-003",
        ),
        (
            "gpustack/server/custom_cache.py",
            "from gpustack.mixins.active_record import register_post_commit_hook\n"
            "register_post_commit_hook('worker', lambda _e: None)\n",
            "PERF-004",
        ),
    ],
)
def test_check_perf_guardrails_flags_prohibited_patterns(
    rel_path, source, expected_rule
):
    errors = check_perf_guardrails.check_source(rel_path, source)
    assert any(expected_rule in err for err in errors), errors


def test_check_perf_guardrails_allows_safe_patterns_and_noperf_opt_out():
    safe_sources = [
        # Callable[[AsyncSession, int], ...] is not a held DB session parameter.
        (
            "gpustack/server/controllers.py",
            "from typing import Awaitable, Callable\n"
            "async def flush(fn: Callable[[AsyncSession, int], Awaitable[None]]):\n"
            "    async with async_session() as session:\n"
            "        await fn(session, 1)\n",
        ),
        # Nested inner async helper without a session parameter is not flagged.
        (
            "gpustack/routes/clusters.py",
            "async def route(session: SessionDep):\n"
            "    async def background():\n"
            "        async with async_session() as bg:\n"
            "            return bg\n"
            "    return background\n",
        ),
        # Worker.all with explicit options= is allowed.
        (
            "gpustack/server/loader.py",
            "async def list_light(session):\n"
            "    return await Worker.all(session, options=[defer(Worker.status)])\n",
        ),
        # Sync blocking calls inside a nested sync helper (e.g. for asyncio.to_thread)
        # or local variable named 'requests' are allowed.
        (
            "gpustack/server/helper.py",
            "import time\n"
            "async def run():\n"
            "    requests = []\n"
            "    requests.append(1)\n"
            "    def _sync():\n"
            "        time.sleep(0.1)\n"
            "    return _sync\n",
        ),
        # Centralized worker cache / service modules may register worker hooks.
        (
            "gpustack/server/worker_derived_cache.py",
            "register_post_commit_hook('worker', bump)\n",
        ),
        (
            "gpustack/server/services.py",
            "register_post_commit_hook('worker', invalidate)\n",
        ),
        # Non-control-plane modules (e.g. worker runtime) are outside scope.
        (
            "gpustack/worker/runner.py",
            "import time\nasync def run():\n    time.sleep(1)\n",
        ),
        # Optional session helper opening async_session() only when session is None.
        (
            "gpustack/api/auth.py",
            "from typing import Optional\n"
            "async def helper(session: Optional[AsyncSession]):\n"
            "    if session is None:\n"
            "        async with async_session() as fresh:\n"
            "            return fresh\n"
            "    return session\n",
        ),
        (
            "gpustack/api/auth.py",
            "from typing import Optional\n"
            "async def helper(session: Optional[AsyncSession]):\n"
            "    if session is not None:\n"
            "        return session\n"
            "    else:\n"
            "        async with async_session() as fresh:\n"
            "            return fresh\n",
        ),
        # Inline # noperf: <reason> opt-out works on the flagged line.
        (
            "gpustack/server/loader.py",
            "async def loader(session: AsyncSession):\n"
            "    async with async_session() as s2:  # noperf: guarded early return\n"
            "        return s2\n",
        ),
    ]
    for rel_path, source in safe_sources:
        assert check_perf_guardrails.check_source(rel_path, source) == []
