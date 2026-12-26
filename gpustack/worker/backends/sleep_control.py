"""Lets the Worker that owns a vLLM engine put it to sleep and wake it.

Runs inside the engine's container, as the middleware vLLM is started with, so
it only uses the standard library. vLLM has endpoints for this as well, but only
in its development mode, which GPUStack leaves off. This one answers a single path,
and only to the holder of the secret the container was started with.

SGLang engines use what is here as well, see ``sglang_sleep_control``.
"""

import asyncio
import contextlib
import hmac
import importlib.metadata
import inspect
import json
import os
import time

PATH = "/gpustack/sleep-control"
TOKEN_ENV = "GPUSTACK_SLEEP_CONTROL_TOKEN"
TOKEN_HEADER = b"x-gpustack-sleep-token"
# On an answer that was given instead of the engine: it never saw the request. The
# value is what the request came with, which the engine does not get to know, so
# that nobody else can say it.
UNTOUCHED_HEADER = b"x-gpustack-request-untouched"
REFUSAL_NONCE_HEADER = b"x-gpustack-refusal-nonce"

# Room for the answers of many adapters, or a long embedding.
_MAX_BODY = 4 * 1024 * 1024
_CACHE_RESET_ATTEMPTS = 20
# The vLLM releases that keep the host copy of their weights when they wake, and
# use it again for the next sleep. Others give it back and need new memory.
_KEEPS_HOST_COPY = frozenset({"0.34.0"})
_CGROUP_ROOT = "/sys/fs/cgroup"
_CGROUP_OF_SELF = "/proc/self/cgroup"


class _Step(Exception):
    """A step that failed, by the name the Worker reports."""


class SleepControlMiddleware:
    """Serves the control path and keeps requests away from a sleeping engine."""

    def __init__(self, app):
        self._app = app
        self._token = os.environ.get(TOKEN_ENV, "").encode()
        if not self._token:
            raise RuntimeError(f"{TOKEN_ENV} is required")
        self._lock = asyncio.Lock()
        # None while awake. A failed change leaves it unknown ("broken"): the
        # Worker removes such a container instead of trusting it.
        self._level = None
        self._broken = False
        # Whatever the Worker wants to find again after it was restarted.
        self._note = None
        # Whether the weights are in host memory, asleep or not.
        self._host_copy = False
        # The change that is being made, None between changes. The level is the
        # last one that was reached: memory is not free before `sleep` is over.
        self._changing = None
        # Whether only the Worker may use the engine, awake or not. It is what
        # keeps out requests that were on their way when the engine was taken
        # out of service, and all others until it has proven to be intact.
        self._held = False
        # When a hold that nobody renews ends by itself, on the monotonic clock.
        self._held_until = None
        # Requests the engine has not finished yet.
        self._active = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            if self._is_held:
                await receive()
                await send({"type": "websocket.close", "code": 1013})
                return
            await self._pass_on(scope, receive, _without_mark(send))
            return
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        if scope["path"] == PATH:
            if not self._is_owner(scope):
                await _answer(send, 404, {"detail": "Not Found"})
                return
            await self._control(scope, receive, send)
            return
        nonce, refuse, send = _take_nonce(scope), send, _without_mark(send)
        if scope["method"] in ("GET", "HEAD"):
            await self._app(scope, receive, send)
            return
        if self._closed:
            # It would wait for memory that is not there.
            await _refuse(refuse, "The engine is asleep", nonce)
            return
        if self._is_held and not self._is_owner(scope):
            await _refuse(refuse, "The engine is out of service", nonce)
            return
        await self._pass_on(scope, receive, send)

    async def _pass_on(self, scope, receive, send):
        self._active += 1
        try:
            await self._app(scope, receive, send)
        finally:
            self._active -= 1

    @property
    def _closed(self):
        """Whether the engine cannot take requests, or soon will not."""
        return self._level is not None or self._changing is not None or self._broken

    @property
    def _is_held(self):
        return self._held or (
            self._held_until is not None and time.monotonic() < self._held_until
        )

    def _hold(self, lease):
        """Refuse everybody but the Worker.

        Args:
            lease: Seconds after which that ends unless it is asked for again,
                None to go on until `release`. It never shortens such a hold.
        """
        if lease is None:
            self._held = True
        else:
            self._held_until = time.monotonic() + lease

    def _is_owner(self, scope):
        given = [v for k, v in scope["headers"] if k.lower() == TOKEN_HEADER]
        return len(given) == 1 and hmac.compare_digest(given[0], self._token)

    def _engine(self, scope):
        return scope["app"].state.engine_client

    def _status(self):
        status = {
            "level": self._level,
            "broken": self._broken,
            "note": self._note,
        }
        if self._changing is not None:
            status["in_progress"] = self._changing
        if self._level is None and self._host_copy:
            status["host_copy"] = True
        if self._is_held:
            status["held"] = True
            status["active"] = self._active
        try:
            limit, used = _container_memory()
        except (OSError, ValueError, KeyError):
            return status
        status["container_memory_checked"] = True
        status["container_memory"] = {"limit": limit, "used": used}
        return status

    async def _control(self, scope, receive, send):
        if scope["method"] == "GET":
            await _answer(send, 200, self._status())
            return
        try:
            order = _checked(json.loads(await _read(receive)))
            action = order["action"]
        except (ValueError, KeyError, TypeError):
            await _answer(send, 400, {"detail": "Invalid request"})
            return
        engine = self._engine(scope)
        async with self._lock:
            try:
                if self._broken:
                    raise _Step("earlier failure")
                if action == "sleep":
                    if self._level is None:
                        async with self._change(action):
                            await self._sleep(engine, order)
                            self._level, self._note = order["level"], order.get("note")
                            self._host_copy = order["level"] == 1
                elif action == "wake":
                    if self._level is not None:
                        async with self._change(action):
                            await self._wake_within(order.get("timeout"), engine)
                            self._host_copy = self._host_copy and _keeps_host_copy()
                            self._level = None
                elif action == "hold":
                    self._hold(order.get("lease"))
                elif action == "release":
                    if self._level is not None:
                        raise _Step("release: asleep")
                    self._held, self._held_until = False, None
                else:
                    await _answer(send, 400, {"detail": "Unknown action"})
                    return
            except _Step as e:
                await _answer(send, 500, {"detail": str(e), **self._status()})
                return
        await _answer(send, 200, self._status())

    @contextlib.asynccontextmanager
    async def _change(self, action):
        """Keep requests away, and tell that nothing is reached yet.

        Requests are refused before the engine starts to let go of its memory.
        However the change is cut short, what the engine holds is unknown then.
        """
        self._changing = action
        try:
            yield
        except BaseException:
            self._broken = True
            raise
        finally:
            self._changing = None

    async def _sleep(self, engine, order):
        level = order["level"]
        # Newer engines abort running requests unless told to wait for them.
        waits = "mode" in inspect.signature(engine.sleep).parameters
        options = {"mode": "wait"} if waits else {}
        await _step("sleep", engine.sleep(level=level, **options), order.get("timeout"))

    async def _wake_within(self, timeout, engine):
        """All steps of waking share one limit, so the Worker knows when it ends."""
        try:
            await asyncio.wait_for(self._wake(engine), timeout)
        except asyncio.TimeoutError as e:
            raise _Step(f"wake: TimeoutError after {timeout} s") from e

    async def _wake(self, engine):
        if self._level == 1:
            await _step("wake_up", engine.wake_up())
        else:
            await _step("wake_up weights", engine.wake_up(tags=["weights"]))
            await _step("reload_weights", engine.collective_rpc("reload_weights"))
            await _step("wake_up kv_cache", engine.wake_up(tags=["kv_cache"]))
            for _ in range(_CACHE_RESET_ATTEMPTS):
                # Engines without a result have reset it when the call returns.
                if await _step("reset_prefix_cache", engine.reset_prefix_cache()) in (
                    True,
                    None,
                ):
                    break
                await asyncio.sleep(0.1)
            else:
                raise _Step("reset_prefix_cache: still in use")


def _container_memory():
    """What the kernel allows this container to use, and what it uses for good.

    Files that were read stay in memory until somebody needs it. They count as
    used, but nothing is stopped for want of that memory.

    Returns:
        The limit in bytes, None without one, and the bytes in use.

    Raises:
        OSError, ValueError, KeyError: It cannot be told.
    """
    if os.path.exists(os.path.join(_CGROUP_ROOT, "cgroup.controllers")):
        at = _own_cgroup(_CGROUP_ROOT, "")
        # Beyond the lower one nothing is killed, but everything crawls.
        limits = [_read_text(at, name) for name in ("memory.max", "memory.high")]
        limits = [int(limit) for limit in limits if limit != "max"]
        used, prefix = "memory.current", ""
    else:
        at = _own_cgroup(os.path.join(_CGROUP_ROOT, "memory"), "memory")
        limits = [int(_read_text(at, "memory.limit_in_bytes"))]
        used, prefix = "memory.usage_in_bytes", "total_"
    used = int(_read_text(at, used))
    lines = _read_text(at, "memory.stat").splitlines()
    stat = {name: int(value) for name, value in map(str.split, lines)}
    if prefix:
        limits.append(stat["hierarchical_memory_limit"])
    # Shared memory is no file cache: these two leave it out.
    files = stat[f"{prefix}active_file"] + stat[f"{prefix}inactive_file"]
    host = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    # Without a limit, version 1 names a number no host reaches.
    limit = min((limit for limit in limits if limit < host), default=None)
    return limit, max(0, used - files)


def _own_cgroup(root, controller):
    """The directory of this container.

    A privileged container sees the groups of the whole host, any other one only
    its own, as the root.
    """
    with open(_CGROUP_OF_SELF) as f:
        for line in f:
            _, names, path = line.rstrip("\n").split(":", 2)
            own = os.path.join(root, path.lstrip("/"))
            if controller in names.split(",") and os.path.isdir(own):
                return own
    return root


def _read_text(directory, name):
    with open(os.path.join(directory, name)) as f:
        return f.read().strip()


def _keeps_host_copy():
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return False
    return version.partition("+")[0] in _KEEPS_HOST_COPY


async def _step(name, call, timeout=None):
    try:
        return await asyncio.wait_for(call, timeout)
    except Exception as e:
        raise _Step(f"{name}: {type(e).__name__}: {e}"[:500]) from e


def _checked(order):
    if order["action"] == "sleep" and order["level"] not in (1, 2):
        raise ValueError("level")
    if order.get("lease") is not None:
        order["lease"] = float(order["lease"])
    return order


async def _read(receive):
    body = b""
    while True:
        message = await receive()
        if message["type"] != "http.request":
            raise ValueError("disconnected")
        body += message.get("body", b"")
        if len(body) > _MAX_BODY:
            raise ValueError("too large")
        if not message.get("more_body"):
            return body


def _take_nonce(scope):
    """What a refusal is marked with, None if nobody asked for that.

    The engine must not see it, or it could mark an answer of its own.
    """
    given = [v for k, v in scope["headers"] if k.lower() == REFUSAL_NONCE_HEADER]
    if not given:
        return None
    scope["headers"] = [
        (k, v) for k, v in scope["headers"] if k.lower() != REFUSAL_NONCE_HEADER
    ]
    return given[0] if len(given) == 1 else None


def _without_mark(send):
    """Pass on what the engine answers, but not that it never saw the request."""

    async def pass_on(message):
        if any(k.lower() == UNTOUCHED_HEADER for k, _ in message.get("headers") or ()):
            headers = [
                (k, v) for k, v in message["headers"] if k.lower() != UNTOUCHED_HEADER
            ]
            message = {**message, "headers": headers}
        await send(message)

    return pass_on


async def _refuse(send, detail, nonce):
    mark = [(UNTOUCHED_HEADER, nonce)] if nonce else []
    await _answer(send, 503, {"detail": detail}, mark)


async def _answer(send, status, content, headers=()):
    body = json.dumps(content).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *headers,
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
