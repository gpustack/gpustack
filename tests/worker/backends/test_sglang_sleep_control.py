"""The plugin inside an SGLang engine's container that controls its sleep."""

import asyncio
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from gpustack.worker.backends import sleep_control

PATH = sleep_control.PATH
TOKEN = "secret"
ADMIN_PATHS = {"/release_memory_occupation", "/update_weights_from_disk"}
# SGLang guards it like the others, but calls it itself.
SELF_CALLED = "/freeze_gc"


class Manager:
    """SGLang's tokenizer manager: records what it was asked, in order."""

    model_path = "/models/m"

    def __init__(self, *, fail=None, busy=False, reloaded=True):
        self.calls = []
        self.served_model_name = "m"
        self._fail, self._busy, self._reloaded = fail, busy, reloaded

    async def _record(self, *call):
        self.calls.append(call)
        if call[0] == self._fail:
            raise RuntimeError("out of memory")

    async def flush_cache(self, timeout_s=None):
        await self._record("flush")
        return SimpleNamespace(success=not self._busy)

    async def release_memory_occupation(self, obj, request=None):
        await self._record("release", obj.tags)

    async def resume_memory_occupation(self, obj, request=None):
        await self._record("resume", tuple(obj.tags))

    async def update_weights_from_disk(self, obj, request=None):
        await self._record("reload", obj.model_path, obj.flush_cache)
        # Some versions take the path for the name of the model.
        self.served_model_name = obj.model_path
        return self._reloaded, "cannot read", 0


@pytest.fixture
def engine(monkeypatch):
    """The parts of SGLang that the plugin touches, and the plugin itself."""
    requests = []

    async def application(scope, receive, send):
        if scope["type"] == "http":
            requests.append(scope["path"])
            await engine.gate.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"inference"})
        else:
            await send({"type": f"{scope['type']}.accept"})

    class AuthLevel:
        NORMAL, ADMIN = "normal", "admin"

    class Request:
        def __init__(self, tags=None, **fields):
            self.tags = tags
            self.__dict__.update(fields)

    server = SimpleNamespace(
        app=SimpleNamespace(build_middleware_stack=lambda: application),
        _global_state=None,
    )
    modules = {
        "sglang": {},
        "sglang.srt": {},
        "sglang.srt.entrypoints": {"http_server": server},
        "sglang.srt.utils": {},
        "sglang.srt.utils.auth": {
            "AuthLevel": AuthLevel,
            "_get_auth_level_from_app_and_scope": lambda app, scope: (
                AuthLevel.ADMIN
                if scope["path"] in ADMIN_PATHS | {SELF_CALLED}
                else AuthLevel.NORMAL
            ),
        },
        "sglang.srt.managers": {},
        "sglang.srt.managers.io_struct": {
            "ReleaseMemoryOccupationReqInput": Request,
            "ResumeMemoryOccupationReqInput": Request,
            "UpdateWeightFromDiskReqInput": Request,
        },
    }
    for name, content in modules.items():
        module = ModuleType(name)
        module.__dict__.update(content)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["sglang.srt.utils"].auth = sys.modules["sglang.srt.utils.auth"]
    monkeypatch.setitem(sys.modules, "gpustack_sleep_control", sleep_control)
    monkeypatch.setenv(sleep_control.TOKEN_ENV, TOKEN)
    from gpustack.worker.backends import sglang_sleep_control as plugin

    def start(*arguments, **manager):
        monkeypatch.setattr(sys, "argv", ["sglang", "serve", *arguments])
        server._global_state = SimpleNamespace(tokenizer_manager=Manager(**manager))
        plugin.install()
        engine.control = server.app.build_middleware_stack()
        engine.gate = asyncio.Event()
        engine.gate.set()
        return server._global_state.tokenizer_manager

    engine = SimpleNamespace(
        start=start, requests=requests, plugin=plugin, server=server
    )
    return engine


async def _call(engine, method="GET", path=PATH, body=None, token=TOKEN, type="http"):
    headers = [(b"x-gpustack-sleep-token", token.encode())] if token else []
    sent = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(body or {}).encode()}

    async def send(message):
        sent.append(message)

    scope = {"type": type, "path": path, "headers": headers, "method": method}
    await engine.control(scope, receive, send)
    if type != "http":
        return sent
    try:
        return sent[0]["status"], json.loads(sent[1]["body"])
    except ValueError:
        return sent[0]["status"], sent[1]["body"]


async def _sleep(engine, level, **order):
    body = {"action": "sleep", "level": level, "note": [1], **order}
    return await _call(engine, "POST", body=body)


async def _wake(engine):
    return await _call(engine, "POST", body={"action": "wake"})


KEEP = "--enable-weights-cpu-backup"


@pytest.mark.asyncio
async def test_weights_in_host_memory_come_back_without_reading_them(engine):
    manager = engine.start(KEEP)
    assert (await _call(engine))[1]["only_level"] == 1

    status, body = await _sleep(engine, 1)
    assert status == 200 and (body["level"], body["note"]) == (1, [1])
    status, body = await _wake(engine)
    assert status == 200 and body["level"] is None

    assert manager.calls == [
        ("flush",),
        ("release", None),
        ("resume", ("weights", "cuda_graph")),
        ("resume", ("kv_cache",)),
        ("flush",),
    ]


@pytest.mark.asyncio
async def test_weights_that_were_given_up_are_read_before_the_cache_returns(engine):
    manager = engine.start()
    assert (await _call(engine))[1]["only_level"] == 2

    await _sleep(engine, 2)
    status, _ = await _wake(engine)

    assert status == 200
    assert manager.calls[2:] == [
        ("resume", ("weights", "cuda_graph")),
        ("reload", "/models/m", False),
        ("resume", ("kv_cache",)),
        ("flush",),
    ]
    assert manager.served_model_name == "m"


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments, level", [((KEEP,), 2), ((), 1)])
async def test_a_level_it_was_not_started_for_fails(engine, arguments, level):
    manager = engine.start(*arguments)
    status, _ = await _sleep(engine, level)
    assert status == 500
    assert manager.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, "wrong"])
async def test_nobody_else_reaches_what_the_engine_holds(engine, token):
    manager = engine.start(KEEP)
    body = {"action": "sleep", "level": 1}
    assert (await _call(engine, "POST", body=body, token=token))[0] == 404
    for path in ADMIN_PATHS:
        assert (await _call(engine, "POST", path=path, token=token))[0] == 404
    assert manager.calls == [] and engine.requests == []
    assert (await _call(engine, "POST", path="/generate", token=token))[0] == 200


@pytest.mark.asyncio
async def test_the_engine_can_freeze_its_garbage_collection_once_warm(engine):
    engine.start(KEEP)
    assert (await _call(engine, "POST", path=SELF_CALLED))[0] == 200
    assert engine.requests == [SELF_CALLED]


@pytest.mark.asyncio
async def test_a_sleeping_engine_is_healthy_and_refuses_requests(engine):
    engine.start(KEEP)
    await _sleep(engine, 1)

    assert (await _call(engine, path="/health"))[0] == 200
    assert (await _call(engine, path="/health_generate"))[0] == 200
    assert (await _call(engine, "POST", path="/generate"))[0] == 503
    assert engine.requests == []
    sent = await _call(engine, path="/v1/realtime", type="websocket")
    assert sent == [{"type": "websocket.close", "code": 1013}]


@pytest.mark.asyncio
async def test_memory_is_released_only_after_the_last_request(engine):
    manager = engine.start(KEEP)
    engine.gate.clear()
    request = asyncio.create_task(_call(engine, "POST", path="/generate"))
    await asyncio.sleep(0)
    sleep = asyncio.create_task(_sleep(engine, 1))
    await asyncio.sleep(0.01)

    assert manager.calls == []
    # New ones are refused at once.
    assert (await _call(engine, "POST", path="/generate"))[0] == 503

    engine.gate.set()
    assert (await request)[0] == 200
    assert (await sleep)[0] == 200
    assert manager.calls == [("flush",), ("release", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "manager, order, detail",
    [
        ({"busy": True}, {}, "flush_cache"),
        ({"fail": "release"}, {}, "release_memory_occupation"),
    ],
)
async def test_a_failed_sleep_is_never_trusted_again(engine, manager, order, detail):
    engine.start(KEEP, **manager)
    status, body = await _sleep(engine, 1, **order)
    assert status == 500 and body["broken"] is True and detail in body["detail"]
    assert (await _call(engine, "POST", path="/generate"))[0] == 503
    assert (await _wake(engine))[0] == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("manager", [{"reloaded": False}, {"fail": "reload"}])
async def test_weights_that_cannot_be_read_again_fail_the_wake(engine, manager):
    engine.start(**manager)
    await _sleep(engine, 2)
    status, body = await _wake(engine)
    assert status == 500 and body["broken"] is True
    assert "update_weights_from_disk" in body["detail"]


@pytest.mark.asyncio
async def test_a_request_that_never_ends_ends_the_sleep(engine):
    manager = engine.start(KEEP)
    engine.gate.clear()
    request = asyncio.create_task(_call(engine, "POST", path="/generate"))
    await asyncio.sleep(0)
    status, body = await _sleep(engine, 1, timeout=0.01)
    assert status == 500 and "finish requests" in body["detail"]
    assert manager.calls == []
    engine.gate.set()
    await request


def test_the_engine_does_not_start_without_its_control(engine, monkeypatch):
    monkeypatch.delattr(sys.modules["sglang.srt.utils.auth"], "AuthLevel")
    with pytest.raises(SystemExit):
        engine.plugin.install()


def test_other_processes_of_the_engine_are_left_alone(engine, monkeypatch):
    build = engine.server.app.build_middleware_stack
    monkeypatch.setattr(
        engine.plugin.multiprocessing, "parent_process", lambda: object()
    )
    engine.plugin.install()
    assert engine.server.app.build_middleware_stack is build


@pytest.mark.asyncio
async def test_a_level_is_reported_only_once_memory_is_released(engine):
    engine.start(KEEP)
    engine.gate.clear()
    request = asyncio.create_task(_call(engine, "POST", path="/generate"))
    await asyncio.sleep(0)
    sleep = asyncio.create_task(_sleep(engine, 1))
    await asyncio.sleep(0.01)

    status = (await _call(engine))[1]
    assert (status["level"], status["note"]) == (None, None)
    assert status["in_progress"] == "sleep"
    assert (await _call(engine, path="/health"))[1] == {"asleep": True}
    sent = await _call(engine, path="/v1/realtime", type="websocket")
    assert sent == [{"type": "websocket.close", "code": 1013}]

    engine.gate.set()
    await request
    status = (await sleep)[1]
    assert (status["level"], status["note"]) == (1, [1])
    assert "in_progress" not in status
