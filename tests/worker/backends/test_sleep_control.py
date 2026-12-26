"""The middleware inside the engine's container that controls its sleep."""

import asyncio
import json
from types import SimpleNamespace
from typing import List, Optional

import pytest

from gpustack.utils.engine_sleep import (
    REFUSAL_NONCE_HEADER,
    REQUEST_UNTOUCHED_HEADER,
)
from gpustack.worker.backends import sleep_control
from gpustack.worker.backends.sleep_control import PATH, SleepControlMiddleware

TOKEN = "secret"


class Engine:
    """Records what it was asked, in order."""

    def __init__(self, *, fail: Optional[str] = None, busy_resets: int = 0):
        self.calls: List[tuple] = []
        self._fail = fail
        self._busy_resets = busy_resets

    async def _record(self, *call):
        self.calls.append(call)
        if call[0] == self._fail:
            raise RuntimeError("out of memory")

    async def sleep(self, level=1, mode="abort"):
        await self._record("sleep", level, mode)

    async def wake_up(self, tags=None):
        await self._record("wake_up", tuple(tags) if tags else None)

    async def collective_rpc(self, method):
        await self._record("collective_rpc", method)

    async def reset_prefix_cache(self):
        await self._record("reset_prefix_cache")
        if self._busy_resets:
            self._busy_resets -= 1
            return False
        return True


class OldEngine(Engine):
    """An engine whose sleep has no mode and always waits."""

    async def sleep(self, level=1):
        await self._record("sleep", level)


async def _app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"inference"})


async def _call(
    middleware, method="GET", path=PATH, body=None, token: Optional[str] = TOKEN
):
    headers = [(b"x-gpustack-sleep-token", token.encode())] if token else []
    messages = [
        {"type": "http.request", "body": json.dumps(body or {}).encode()},
    ]
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": headers,
        "app": SimpleNamespace(state=SimpleNamespace(engine_client=middleware.engine)),
    }
    await middleware(scope, receive, send)
    status = sent[0]["status"]
    content = sent[1]["body"]
    try:
        return status, json.loads(content)
    except ValueError:
        return status, content


@pytest.fixture(autouse=True)
def no_cgroup(monkeypatch, tmp_path):
    """The control must not report the memory of the machine that runs the tests."""
    monkeypatch.setattr(sleep_control, "_CGROUP_ROOT", str(tmp_path / "none"))


@pytest.fixture
def make(monkeypatch):
    monkeypatch.setenv(sleep_control.TOKEN_ENV, TOKEN)

    def build(engine=None):
        middleware = SleepControlMiddleware(_app)
        middleware.engine = engine or Engine()
        return middleware

    return build


def test_it_does_not_start_without_its_secret(monkeypatch):
    monkeypatch.delenv(sleep_control.TOKEN_ENV, raising=False)
    with pytest.raises(RuntimeError):
        SleepControlMiddleware(_app)


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, "wrong", TOKEN + "x"])
async def test_only_the_holder_of_the_secret_finds_the_control(make, token):
    middleware = make()
    status, _ = await _call(
        middleware, "POST", body={"action": "sleep", "level": 1}, token=token
    )
    assert status == 404
    assert middleware.engine.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/sleep", "/wake_up", "/collective_rpc"])
async def test_the_engine_s_own_management_paths_are_left_to_the_engine(make, path):
    """They exist only in development mode, which the engine is not started in."""
    status, body = await _call(make(), "POST", path=path)
    assert (status, body) == (200, b"inference")


@pytest.mark.asyncio
async def test_a_sleeping_engine_refuses_requests_and_still_answers_probes(make):
    middleware = make()
    status, body = await _call(
        middleware, "POST", body={"action": "sleep", "level": 1, "note": [1]}
    )
    assert status == 200 and body == {"level": 1, "broken": False, "note": [1]}
    assert middleware.engine.calls == [("sleep", 1, "wait")]

    assert (await _call(middleware, "POST", path="/v1/completions"))[0] == 503
    assert (await _call(middleware, "GET", path="/health")) == (200, b"inference")


@pytest.mark.asyncio
async def test_an_engine_without_modes_is_asked_plainly(make):
    middleware = make(OldEngine())
    await _call(middleware, "POST", body={"action": "sleep", "level": 2})
    assert middleware.engine.calls == [("sleep", 2)]


@pytest.mark.asyncio
async def test_asking_twice_does_it_once(make):
    middleware = make()
    for _ in range(2):
        await _call(middleware, "POST", body={"action": "sleep", "level": 1})
    for _ in range(2):
        status, body = await _call(middleware, "POST", body={"action": "wake"})
        assert status == 200 and body["level"] is None
    assert middleware.engine.calls == [("sleep", 1, "wait"), ("wake_up", None)]


@pytest.mark.asyncio
async def test_level_two_loads_the_weights_before_the_cache_comes_back(make):
    middleware = make(Engine(busy_resets=2))
    await _call(middleware, "POST", body={"action": "sleep", "level": 2})
    status, _ = await _call(middleware, "POST", body={"action": "wake"})
    assert status == 200
    assert middleware.engine.calls[1:] == [
        ("wake_up", ("weights",)),
        ("collective_rpc", "reload_weights"),
        ("wake_up", ("kv_cache",)),
        ("reset_prefix_cache",),
        ("reset_prefix_cache",),
        ("reset_prefix_cache",),
    ]
    assert (await _call(middleware, "POST", path="/v1/completions"))[0] == 200


@pytest.mark.asyncio
async def test_a_failed_change_is_never_trusted_again(make):
    middleware = make(Engine(fail="collective_rpc"))
    await _call(middleware, "POST", body={"action": "sleep", "level": 2})
    status, body = await _call(middleware, "POST", body={"action": "wake"})
    assert status == 500 and body["broken"] is True
    assert "reload_weights" in body["detail"]

    status, body = await _call(middleware, "POST", body={"action": "wake"})
    assert status == 500 and body["detail"] == "earlier failure"
    assert (await _call(middleware))[1]["broken"] is True
    assert (await _call(middleware, "POST", path="/v1/completions"))[0] == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", [{"action": "nap"}, {"level": 1}, {"action": "sleep", "level": "x"}]
)
async def test_an_unknown_request_changes_nothing(make, body):
    middleware = make()
    status, _ = await _call(middleware, "POST", body=body)
    assert status == 400
    assert middleware.engine.calls == []


@pytest.mark.asyncio
async def test_a_slow_sleep_ends_at_its_timeout(make):
    class Slow(Engine):
        async def sleep(self, level=1, mode="abort"):
            await asyncio.sleep(10)

    middleware = make(Slow())
    status, body = await _call(
        middleware, "POST", body={"action": "sleep", "level": 1, "timeout": 0.01}
    )
    assert status == 500 and body["detail"].startswith("sleep: TimeoutError")


@pytest.mark.asyncio
@pytest.mark.parametrize("level", [1, 2])
async def test_a_wake_that_hangs_ends_at_its_timeout(make, level):
    """The Worker that asks next is told so instead of waiting for it."""

    class Stuck(Engine):
        async def wake_up(self, tags=None):
            if tags != ["weights"]:
                await asyncio.sleep(10)

    middleware = make(Stuck())
    await _call(middleware, "POST", body={"action": "sleep", "level": level})
    status, body = await _call(
        middleware, "POST", body={"action": "wake", "timeout": 0.01}
    )
    assert status == 500 and body["detail"].startswith("wake: TimeoutError")
    status = (await _call(middleware))[1]
    assert status["broken"] is True and "in_progress" not in status
    assert (await _call(middleware, "POST", path="/v1/completions"))[0] == 503


@pytest.mark.asyncio
async def test_a_level_is_reported_only_once_it_is_reached(make):
    """Whoever asks in the middle must not count on memory still in use."""
    let_go = asyncio.Event()

    class Slow(Engine):
        async def sleep(self, level=1, mode="abort"):
            await let_go.wait()

        async def wake_up(self, tags=None):
            await let_go.wait()

    middleware = make(Slow())
    sleep = asyncio.create_task(
        _call(middleware, "POST", body={"action": "sleep", "level": 1, "note": [1]})
    )
    await asyncio.sleep(0.01)
    assert (await _call(middleware))[1] == {
        "level": None,
        "broken": False,
        "note": None,
        "in_progress": "sleep",
    }
    assert (await _call(middleware, "POST", path="/v1/completions"))[0] == 503

    let_go.set()
    done = {"level": 1, "broken": False, "note": [1]}
    assert await sleep == (200, done)
    assert (await _call(middleware))[1] == done

    let_go.clear()
    wake = asyncio.create_task(_call(middleware, "POST", body={"action": "wake"}))
    await asyncio.sleep(0.01)
    status = (await _call(middleware))[1]
    assert (status["level"], status["in_progress"]) == (1, "wake")
    let_go.set()
    assert (await wake)[1]["level"] is None
    assert (await _call(middleware, "POST", path="/v1/completions"))[0] == 200


@pytest.mark.asyncio
async def test_a_sleep_that_failed_or_was_cut_short_reached_no_level(make):
    middleware = make(Engine(fail="sleep"))
    body = {"action": "sleep", "level": 1, "note": [1]}
    status, answer = await _call(middleware, "POST", body=body)
    assert status == 500
    assert (answer["level"], answer["note"], answer["broken"]) == (None, None, True)
    assert (await _call(middleware, "POST", path="/v1/completions"))[0] == 503

    class Slow(Engine):
        async def sleep(self, level=1, mode="abort"):
            await asyncio.sleep(10)

    middleware = make(Slow())
    sleep = asyncio.create_task(_call(middleware, "POST", body=body))
    await asyncio.sleep(0.01)
    sleep.cancel()
    await asyncio.gather(sleep, return_exceptions=True)
    status = (await _call(middleware))[1]
    assert status["broken"] is True and "in_progress" not in status


INFERENCE = "/v1/completions"


@pytest.mark.asyncio
async def test_while_held_only_the_worker_reaches_the_engine(make):
    middleware = make()
    assert (await _call(middleware, "POST", body={"action": "hold"}))[0] == 200

    async def refused():
        stray, _ = await _call(middleware, "POST", path=INFERENCE, token=None)
        guess, _ = await _call(middleware, "POST", path=INFERENCE, token="wrong")
        return (stray, guess) == (503, 503)

    assert await refused()
    assert await _call(middleware, "POST", path=INFERENCE) == (200, b"inference")
    # Health checks go on.
    assert (await _call(middleware, path="/health", token=None))[0] == 200
    for action in ("sleep", "wake"):
        await _call(middleware, "POST", body={"action": action, "level": 1})
        assert await refused(), f"after {action}"
    await _call(middleware, "POST", body={"action": "release"})
    assert not await refused()


@pytest.mark.asyncio
async def test_a_sleeping_engine_is_not_released(make):
    middleware = make()
    await _call(middleware, "POST", body={"action": "hold"})
    await _call(middleware, "POST", body={"action": "sleep", "level": 1})
    status, _ = await _call(middleware, "POST", body={"action": "release"})
    assert status == 500
    assert (await _call(middleware))[1]["held"] is True


@pytest.mark.asyncio
async def test_what_the_engine_still_works_on_is_counted_while_held(make):
    middleware = make()
    assert not {"held", "active"} & set((await _call(middleware))[1])
    entered, finish = asyncio.Event(), asyncio.Event()

    async def slow(scope, receive, send):
        entered.set()
        await finish.wait()
        await _app(scope, receive, send)

    middleware._app = slow
    request = asyncio.create_task(_call(middleware, "POST", path=INFERENCE, token=None))
    await entered.wait()
    _, status = await _call(middleware, "POST", body={"action": "hold"})
    assert (status["held"], status["active"]) == (True, 1)
    finish.set()
    assert (await request)[0] == 200
    assert (await _call(middleware))[1]["active"] == 0


@pytest.mark.asyncio
async def test_a_hold_with_a_lease_ends_by_itself(make, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(sleep_control.time, "monotonic", lambda: now[0])
    middleware = make()
    lease = {"action": "hold", "lease": 20}

    async def refuses():
        status, _ = await _call(middleware, "POST", path=INFERENCE, token=None)
        return status == 503

    _, status = await _call(middleware, "POST", body=lease)
    assert (status["held"], status["active"]) == (True, 0)
    now[0] += 19
    assert await refuses()
    await _call(middleware, "POST", body=lease)
    now[0] += 19
    assert await refuses(), "it was asked for again"
    now[0] += 2
    assert not await refuses()
    assert "held" not in (await _call(middleware))[1]

    # A hold without an end is not given one.
    await _call(middleware, "POST", body={"action": "hold"})
    await _call(middleware, "POST", body=lease)
    now[0] += 60
    assert await refuses()
    await _call(middleware, "POST", body=lease)
    await _call(middleware, "POST", body={"action": "release"})
    assert not await refuses()


async def _infer(middleware, method="POST", nonces=(b"n",)):
    """One request: its status and headers, and the headers the engine saw."""
    sent, seen = [], []
    app = middleware._app

    async def engine(scope, receive, send):
        seen.append(dict(scope["headers"]))
        await app(scope, receive, send)

    async def send(message):
        sent.append(message)

    middleware._app = engine
    name = REFUSAL_NONCE_HEADER.lower().encode()
    headers = [(b"x-other", b"1"), *((name, nonce) for nonce in nonces)]
    scope = {"type": "http", "method": method, "path": INFERENCE, "headers": headers}
    await middleware(scope, None, send)
    middleware._app = app
    return sent[0]["status"], dict(sent[0]["headers"]), seen


@pytest.mark.asyncio
@pytest.mark.parametrize("asleep", [True, False])
async def test_a_refusal_says_that_the_engine_never_saw_the_request(make, asleep):
    middleware = make()
    action = "sleep" if asleep else "hold"
    await _call(middleware, "POST", body={"action": action, "level": 1})
    mark = REQUEST_UNTOUCHED_HEADER.lower().encode()

    status, headers, seen = await _infer(middleware)
    assert (status, headers[mark], seen) == (503, b"n", [])
    for unclear in ((), (b"n", b"m")):
        status, headers, _ = await _infer(middleware, nonces=unclear)
        assert status == 503 and mark not in headers


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "GET"])
@pytest.mark.parametrize(
    "name", [b"x-gpustack-request-untouched", b"X-GPUStack-Request-Untouched"]
)
async def test_an_engine_cannot_say_that_it_never_saw_a_request(make, method, name):
    """Nor does it learn what the gate would say it with."""
    middleware = make()

    async def forges(scope, receive, send):
        headers = [(name, b"n"), (b"x-engine", b"1")]
        await send({"type": "http.response.start", "status": 503, "headers": headers})
        await send({"type": "http.response.body", "body": b"done"})

    middleware._app = forges
    status, headers, (seen,) = await _infer(middleware, method)
    assert (status, headers) == (503, {b"x-engine": b"1"})
    assert seen == {b"x-other": b"1"}


@pytest.mark.asyncio
async def test_no_websocket_is_opened_while_held(make):
    middleware = make()
    await _call(middleware, "POST", body={"action": "hold"})
    sent, reached = [], []

    async def app(scope, receive, send):
        reached.append(scope)

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    middleware._app = app
    scope = {"type": "websocket", "path": "/v1/realtime", "headers": []}
    await middleware(scope, receive, send)
    assert [m["type"] for m in sent] == ["websocket.close"] and not reached
    await _call(middleware, "POST", body={"action": "release"})
    await middleware(scope, receive, send)
    assert len(reached) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version, levels, kept",
    [
        ("0.34.0", [1], True),
        ("0.34.0+cu130", [1, 1], True),
        # It drops the copy when it is to read its weights from disk.
        ("0.34.0", [1, 2], False),
        # These allocate the copy anew for every sleep.
        ("0.33.0", [1], False),
        (None, [1], False),
    ],
)
async def test_an_awake_engine_tells_whether_it_holds_a_host_copy(
    make, monkeypatch, version, levels, kept
):
    def installed(name):
        if version is None:
            raise sleep_control.importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(sleep_control.importlib.metadata, "version", installed)
    middleware = make()
    assert "host_copy" not in (await _call(middleware, "GET"))[1]
    for level in levels:
        await _call(middleware, "POST", body={"action": "sleep", "level": level})
        await _call(middleware, "POST", body={"action": "wake"})
    assert (await _call(middleware, "GET"))[1].get("host_copy", False) is kept


MiB = 1024**2
NO_LIMIT_V1 = 9223372036854771712


@pytest.fixture
def cgroup(monkeypatch, tmp_path):
    """The files the kernel shows an engine, on a host with 1024 MiB."""
    root, of_self = tmp_path / "cgroup", tmp_path / "self"
    monkeypatch.setattr(sleep_control, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(sleep_control, "_CGROUP_OF_SELF", str(of_self))
    sizes = {"SC_PAGE_SIZE": MiB, "SC_PHYS_PAGES": 1024}
    monkeypatch.setattr(sleep_control.os, "sysconf", sizes.__getitem__)

    def write(files, version=2, path="/", seen_at=""):
        controller = "" if version == 2 else "memory"
        directory = root / controller / seen_at
        directory.mkdir(parents=True)
        if version == 2:
            (root / "cgroup.controllers").write_text("cpu memory\n")
        of_self.write_text(f"3:cpu,cpuacct:/other\n4:{controller}:{path}\n")
        for name, value in files.items():
            (directory / name).write_text(f"{value}\n")

    return write


def _v2(max="max", high="max", current=300 * MiB, stat=None):
    return {
        "memory.max": max,
        "memory.high": high,
        "memory.current": current,
        "memory.stat": stat
        or f"anon 1\nfile {150 * MiB}\nshmem {50 * MiB}\n"
        f"active_file {40 * MiB}\ninactive_file {60 * MiB}",
    }


def _v1(limit=NO_LIMIT_V1, above=NO_LIMIT_V1):
    return {
        "memory.limit_in_bytes": limit,
        "memory.usage_in_bytes": 300 * MiB,
        "memory.stat": f"active_file 1\ninactive_file 1\n"
        f"hierarchical_memory_limit {above}\n"
        f"total_active_file {40 * MiB}\ntotal_inactive_file {60 * MiB}",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version, files, limit",
    [
        (2, _v2(max=800 * MiB), 800 * MiB),
        (2, _v2(max=800 * MiB, high=700 * MiB), 700 * MiB),
        (2, _v2(high=700 * MiB), 700 * MiB),
        (2, _v2(), None),
        (2, _v2(max=2048 * MiB), None),
        (1, _v1(limit=800 * MiB), 800 * MiB),
        (1, _v1(limit=800 * MiB, above=700 * MiB), 700 * MiB),
        (1, _v1(above=700 * MiB), 700 * MiB),
        (1, _v1(), None),
    ],
)
async def test_it_tells_what_its_container_may_use_and_uses(
    make, cgroup, version, files, limit
):
    """Shared memory is in use. Files that were read are not."""
    cgroup(files, version)
    _, status = await _call(make(), "GET")
    assert status["container_memory_checked"] is True
    assert status["container_memory"] == {"limit": limit, "used": 200 * MiB}


@pytest.mark.asyncio
@pytest.mark.parametrize("version, files", [(2, _v2(800 * MiB)), (1, _v1(800 * MiB))])
async def test_a_container_that_sees_all_groups_finds_its_own(
    make, cgroup, version, files
):
    """A privileged one does. Without a match its own group is the root."""
    cgroup(files, version, path="/kubepods/pod1/engine", seen_at="kubepods/pod1/engine")
    _, status = await _call(make(), "GET")
    assert status["container_memory"]["limit"] == 800 * MiB


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "version, files",
    [
        (2, {}),
        (2, {**_v2(), "memory.max": "lots"}),
        (2, _v2(stat="active_file 1")),
        (2, _v2(stat="active_file")),
        (1, {}),
        (1, {**_v1(), "memory.stat": "total_active_file 1\ntotal_inactive_file 1"}),
        (1, {**_v1(), "memory.usage_in_bytes": ""}),
    ],
)
async def test_what_it_cannot_read_it_does_not_tell(make, cgroup, version, files):
    cgroup(files, version)
    code, status = await _call(make(), "GET")
    assert code == 200 and status["level"] is None
    assert not {"container_memory_checked", "container_memory"} & status.keys()


@pytest.mark.asyncio
async def test_it_answers_where_there_are_no_groups(make, monkeypatch, tmp_path):
    monkeypatch.setattr(sleep_control, "_CGROUP_ROOT", str(tmp_path / "missing"))
    monkeypatch.setattr(sleep_control, "_CGROUP_OF_SELF", str(tmp_path / "missing"))
    code, status = await _call(make(), "GET")
    assert code == 200 and "container_memory_checked" not in status
