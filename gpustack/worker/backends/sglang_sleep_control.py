"""Lets the Worker that owns an SGLang engine put it to sleep and wake it.

SGLang loads this as a plugin into the process that serves its HTTP API, where it
wraps the whole application. It answers the same path to the same secret as the
control of vLLM engines does, whose module is mounted beside this one.

An engine that can sleep hides SGLang's own endpoints for this, like those that
replace weights or pause the engine: nobody but the Worker changes what it holds.
"""

import asyncio
import multiprocessing
import sys

from gpustack_sleep_control import (
    PATH,
    SleepControlMiddleware,
    _answer,
    _Step,
    _step,
)

KEEP_WEIGHTS = "--enable-weights-cpu-backup"

_FLUSH_TIMEOUT = 60
# What the engine asks of itself once it is warm. It only spares the objects it
# made so far from garbage collection, and changes nothing a request depends on.
_OWN_CALLS = ("/freeze_gc",)


class SGLangSleepControl(SleepControlMiddleware):
    """Serves the control path and keeps requests away from a sleeping engine."""

    def __init__(self, app, server, auth_level_of, normal):
        super().__init__(app)
        self._server = server
        self._auth_level_of = auth_level_of
        self._normal = normal
        # Whether the weights go to host memory is decided when they are loaded.
        self._only_level = 1 if KEEP_WEIGHTS in sys.argv else 2
        self._requests = 0
        self._idle = asyncio.Event()
        self._idle.set()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan" or (
            scope["type"] == "http" and scope["path"] == PATH
        ):
            await super().__call__(scope, receive, send)
            return
        if scope["type"] == "http":
            if (
                scope["path"] not in _OWN_CALLS
                and self._auth_level_of(self._server.app, scope) != self._normal
            ):
                await _answer(send, 404, {"detail": "Not Found"})
                return
            if self._closed and scope["path"].startswith("/health"):
                # The engine would generate a token to find out.
                await _answer(send, 200, {"asleep": True})
                return
        elif self._closed:
            await receive()
            await send({"type": "websocket.close", "code": 1013})
            return
        # SGLang fails if its memory is taken away while it still uses it.
        self._requests += 1
        self._idle.clear()
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._requests -= 1
            if not self._requests:
                self._idle.set()

    def _engine(self, scope):
        return self._server._global_state.tokenizer_manager

    def _status(self):
        return {**super()._status(), "only_level": self._only_level}

    async def _sleep(self, engine, order):
        from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput

        level, timeout = order["level"], order.get("timeout")
        if level != self._only_level:
            raise _Step(f"sleep: started for level {self._only_level}")
        await _step("finish requests", self._idle.wait(), timeout)
        # Also tells that nothing is left of requests whose client went away.
        await self._flush(engine, timeout)
        await _step(
            "release_memory_occupation",
            engine.release_memory_occupation(ReleaseMemoryOccupationReqInput()),
            timeout,
        )

    async def _wake(self, engine):
        from sglang.srt.managers.io_struct import (
            ResumeMemoryOccupationReqInput,
            UpdateWeightFromDiskReqInput,
        )

        async def resume(*tags):
            await _step(
                f"resume_memory_occupation {' '.join(tags)}",
                engine.resume_memory_occupation(
                    ResumeMemoryOccupationReqInput(tags=list(tags))
                ),
            )

        await resume("weights", "cuda_graph")
        if self._level == 2:
            name = engine.served_model_name
            result = await _step(
                "update_weights_from_disk",
                engine.update_weights_from_disk(
                    UpdateWeightFromDiskReqInput(
                        model_path=engine.model_path, flush_cache=False
                    )
                ),
            )
            if not result[0]:
                raise _Step(f"update_weights_from_disk: {result[1]}"[:500])
            if engine.served_model_name != name:
                # Some versions take the path they loaded for the model's name.
                engine.served_model_name = name
        await resume("kv_cache")
        await self._flush(engine)

    async def _flush(self, engine, timeout=None):
        result = await _step(
            "flush_cache",
            engine.flush_cache(timeout_s=timeout or _FLUSH_TIMEOUT),
            timeout,
        )
        if not result.success:
            raise _Step("flush_cache: still in use")


def install():
    """Wrap the application, or do not let the engine start.

    Called by SGLang in each of its processes; only the first one serves HTTP.
    """
    if multiprocessing.parent_process() is not None:
        return
    try:
        from sglang.srt.entrypoints import http_server
        from sglang.srt.utils import auth

        levels = (auth._get_auth_level_from_app_and_scope, auth.AuthLevel.NORMAL)
        app = http_server.app
        build = app.build_middleware_stack
        app.build_middleware_stack = lambda: SGLangSleepControl(
            build(), http_server, *levels
        )
    except Exception as e:
        # SGLang ignores a plugin that fails, and would serve without it.
        raise SystemExit(f"Cannot install the sleep control: {e!r}") from e
