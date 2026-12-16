"""Unit tests for usage-attribution helpers in ``api/middlewares.py``.

Focus: the direct (cookie-authed) path's ``X-Organization-Id`` validation,
which guards ``consumer_principal_id`` against a spoofed / non-existent
principal id that would otherwise violate the FK and roll back the whole
usage flush batch.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from gpustack.api import middlewares
from gpustack.api.exceptions import ForbiddenException, NotFoundException


class _FakeSessionCtx:
    """Minimal ``async with async_session() as session`` stand-in — the real
    session is never touched because ``resolve_tenant_context`` is stubbed."""

    async def __aenter__(self):
        return SimpleNamespace()

    async def __aexit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def _stub_async_session(monkeypatch):
    monkeypatch.setattr("gpustack.server.db.async_session", lambda: _FakeSessionCtx())


def _stub_tenant_context(monkeypatch, *, result=None, exc=None):
    async def _fake(request, user, x_organization_id=None, session=None):
        if exc is not None:
            raise exc
        return result

    monkeypatch.setattr("gpustack.api.tenant.resolve_tenant_context", _fake)


_REQUEST = SimpleNamespace(state=SimpleNamespace())
_USER = SimpleNamespace(id=5, is_admin=False)


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_returns_validated_id(monkeypatch):
    # A member acting in org 7 → validated current_principal_id → carried.
    _stub_tenant_context(monkeypatch, result=SimpleNamespace(current_principal_id=7))
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") == "7"


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_none_when_no_context(monkeypatch):
    # Admin with no effective org context → None → collector fallback applies.
    _stub_tenant_context(monkeypatch, result=SimpleNamespace(current_principal_id=None))
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") is None


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_nonexistent_id_dropped(monkeypatch):
    # A stale / spoofed id that doesn't resolve to a principal must NOT be
    # trusted — resolve_tenant_context raises NotFound, we swallow it and return
    # None so the FK can't be violated.
    _stub_tenant_context(
        monkeypatch, exc=NotFoundException(message="Organization 999999999 not found")
    )
    assert (
        await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "999999999")
        is None
    )


@pytest.mark.asyncio
async def test_resolve_direct_consumer_org_non_member_dropped(monkeypatch):
    # A real org the caller isn't a member of → Forbidden → dropped (no
    # mis-donation), falls back to the caller.
    _stub_tenant_context(
        monkeypatch, exc=ForbiddenException(message="Not a member of organization 7")
    )
    assert await middlewares._resolve_direct_consumer_org(_REQUEST, _USER, "7") is None


@pytest.mark.asyncio
async def test_request_time_middleware_reraises_after_response_started(caplog):
    messages = []

    async def fail_mid_stream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("stream interrupted")

    async def send(message):
        messages.append(message)

    app = middlewares.RequestTimeMiddleware(fail_mid_stream)
    scope = {"type": "http", "method": "GET", "path": "/v2/models", "headers": []}
    with caplog.at_level("ERROR", logger=middlewares.__name__):
        with pytest.raises(RuntimeError, match="stream interrupted"):
            await app(scope, AsyncMock(), send)

    assert len(messages) == 1
    assert messages[0]["type"] == "http.response.start"
    assert "start_time" in scope["state"]
    assert not [r for r in caplog.records if r.name == middlewares.__name__]


@pytest.mark.asyncio
async def test_model_usage_middleware_passes_through_non_inference_paths():
    observed_send = None

    async def inner(scope, receive, send):
        nonlocal observed_send
        observed_send = send

    async def send(message):
        pass

    app = middlewares.ModelUsageMiddleware(inner)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v2/usage/gateway-metrics",
        "headers": [],
    }
    await app(scope, AsyncMock(), send)

    assert observed_send is send


@pytest.fixture
def refresh_jwt_manager():
    from gpustack.security import JWTManager

    return JWTManager("test-secret-key-for-refresh-middleware-" + "x" * 32)


@pytest.fixture
def refresh_app(refresh_jwt_manager):
    from fastapi import Response
    from gpustack.api.auth import SESSION_COOKIE_NAME

    app = FastAPI()
    app.state.jwt_manager = refresh_jwt_manager
    app.add_middleware(middlewares.RefreshTokenMiddleware)

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    @app.post("/action/{action}")
    async def do_action(action: str, response: Response):
        if action == "logout":
            response.delete_cookie(key=SESSION_COOKIE_NAME)
        elif action == "login_other_user":
            new_token = refresh_jwt_manager.create_jwt_token(username="bob")
            response.set_cookie(key=SESSION_COOKIE_NAME, value=new_token, httponly=True)
        else:
            response.set_cookie(key="theme", value="dark")
        return {"ok": True}

    return app


def _encode_jwt(jwt_manager, payload, *, algorithm=None):
    import jwt as pyjwt

    return pyjwt.encode(
        payload,
        jwt_manager.secret_key,
        algorithm=algorithm or jwt_manager.algorithm,
    )


@pytest.mark.parametrize(
    ("cookie_case", "expect_refresh"),
    [
        ("none", False),
        ("other_cookie", False),
        ("fresh", False),
        ("expiring", True),
        ("expired", False),
        ("invalid", False),
        ("wrong_algorithm", False),
        ("missing_exp", False),
        ("missing_sub", False),
    ],
)
def test_refresh_token_middleware_refreshes_only_expiring_session_cookie(
    refresh_app, refresh_jwt_manager, cookie_case, expect_refresh
):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME

    now = int(time_mod.time())
    cookies = {}
    if cookie_case == "other_cookie":
        cookies["other"] = "value"
    elif cookie_case == "fresh":
        cookies[SESSION_COOKIE_NAME] = refresh_jwt_manager.create_jwt_token(
            username="alice"
        )
    elif cookie_case == "expiring":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"sub": "alice", "exp": now + 5 * 60}
        )
    elif cookie_case == "expired":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"sub": "alice", "exp": now - 60}
        )
    elif cookie_case == "invalid":
        cookies[SESSION_COOKIE_NAME] = "not-a-jwt"
    elif cookie_case == "wrong_algorithm":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager,
            {"sub": "alice", "exp": now + 5 * 60},
            algorithm="HS512",
        )
    elif cookie_case == "missing_exp":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"sub": "alice"}
        )
    elif cookie_case == "missing_sub":
        cookies[SESSION_COOKIE_NAME] = _encode_jwt(
            refresh_jwt_manager, {"exp": now + 5 * 60}
        )

    client = TestClient(refresh_app, cookies=cookies)
    response = client.get("/ping")
    assert response.status_code == 200
    set_cookie = response.headers.get("set-cookie", "")
    if expect_refresh:
        assert f"{SESSION_COOKIE_NAME}=" in set_cookie
        assert "httponly" in set_cookie.lower()
        assert "path=/" in set_cookie.lower()
    else:
        assert set_cookie == ""


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_refresh_token_middleware_sets_secure_only_on_https(
    refresh_app, refresh_jwt_manager, scheme
):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME

    token = _encode_jwt(
        refresh_jwt_manager, {"sub": "alice", "exp": int(time_mod.time()) + 5 * 60}
    )
    client = TestClient(
        refresh_app,
        base_url=f"{scheme}://testserver",
        cookies={SESSION_COOKIE_NAME: token},
    )
    response = client.get("/ping")
    assert response.status_code == 200
    set_cookie = response.headers.get("set-cookie", "").lower()
    assert f"{SESSION_COOKIE_NAME}=" in set_cookie
    assert ("; secure" in set_cookie) is (scheme == "https")


@pytest.mark.parametrize("action", ["logout", "login_other_user", "other_cookie"])
def test_refresh_token_middleware_does_not_override_endpoint_session_cookie(
    refresh_app, refresh_jwt_manager, action
):
    import time as time_mod
    from gpustack.api.auth import SESSION_COOKIE_NAME

    alice_expiring = _encode_jwt(
        refresh_jwt_manager, {"sub": "alice", "exp": int(time_mod.time()) + 5 * 60}
    )
    client = TestClient(refresh_app, cookies={SESSION_COOKIE_NAME: alice_expiring})
    response = client.post(f"/action/{action}")
    assert response.status_code == 200

    session_cookies = [
        header
        for header in response.headers.get_list("set-cookie")
        if header.lstrip().startswith(f"{SESSION_COOKIE_NAME}=")
    ]
    assert len(session_cookies) == 1
    if action == "logout":
        assert "max-age=0" in session_cookies[0].lower()
    elif action == "login_other_user":
        token_val = session_cookies[0].split("=", 1)[1].split(";", 1)[0]
        assert refresh_jwt_manager.decode_jwt_token(token_val)["sub"] == "bob"
    else:
        token_val = session_cookies[0].split("=", 1)[1].split(";", 1)[0]
        assert refresh_jwt_manager.decode_jwt_token(token_val)["sub"] == "alice"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("remaining_at_entry", "expect_refresh"),
    [
        (10, False),
        (15 * 60 + 10, True),
    ],
)
async def test_refresh_token_middleware_evaluates_renewal_at_response_time(
    monkeypatch, refresh_jwt_manager, remaining_at_entry, expect_refresh
):
    """Renewal eligibility must be evaluated when response headers are emitted,
    not at request entry, so long-running requests neither renew expired tokens
    nor miss renewal after entering the renewal window."""
    from gpustack.api.auth import SESSION_COOKIE_NAME

    now = 1_800_000_000.0
    token = _encode_jwt(
        refresh_jwt_manager, {"sub": "alice", "exp": int(now + remaining_at_entry)}
    )

    def fake_decode(raw_token):
        import jwt as pyjwt

        payload = pyjwt.decode(
            raw_token,
            refresh_jwt_manager.secret_key,
            algorithms=[refresh_jwt_manager.algorithm],
            options={"verify_exp": False},
        )
        if payload["exp"] < now:
            raise pyjwt.ExpiredSignatureError("Token expired")
        return payload

    monkeypatch.setattr(refresh_jwt_manager, "decode_jwt_token", fake_decode)
    monkeypatch.setattr(middlewares.time, "time", lambda: now)

    async def slow_endpoint(scope, receive, send):
        nonlocal now
        now += 25.0
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    sent = []

    async def send(message):
        sent.append(message)

    app = middlewares.RefreshTokenMiddleware(slow_endpoint)
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/slow",
        "scheme": "https",
        "headers": [(b"cookie", f"{SESSION_COOKIE_NAME}={token}".encode("latin-1"))],
        "app": SimpleNamespace(state=SimpleNamespace(jwt_manager=refresh_jwt_manager)),
    }
    await app(scope, AsyncMock(), send)

    set_cookies = [
        value.decode("latin-1")
        for key, value in sent[0]["headers"]
        if key == b"set-cookie"
    ]
    assert bool(set_cookies) is expect_refresh


@pytest.mark.asyncio
async def test_model_usage_middleware_holds_non_streaming_response_until_recorded(
    monkeypatch,
):
    events = []

    async def fake_collect(metrics):
        events.append(("recorded", metrics[0].input_token, metrics[0].output_token))

    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", fake_collect)
    payload = {
        "id": "chatcmpl-1",
        "created": 0,
        "model": "qwen3",
        "object": "chat.completion",
        "choices": [],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }
    raw = json.dumps(payload).encode()

    async def inner(scope, receive, send):
        scope["state"]["user"] = _USER
        scope["state"]["model"] = SimpleNamespace(id=1, name="qwen3")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": raw[:15], "more_body": True})
        await send({"type": "http.response.body", "body": raw[15:], "more_body": False})

    sent = []

    async def send(message):
        events.append((message["type"],))
        sent.append(message)

    app = middlewares.RequestTimeMiddleware(middlewares.ModelUsageMiddleware(inner))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
    }
    await app(scope, AsyncMock(), send)

    assert events == [
        ("recorded", 12, 8),
        ("http.response.start",),
        ("http.response.body",),
    ]
    assert sent[0]["status"] == 200
    assert sent[1]["body"] == raw
    assert sent[1]["more_body"] is False


def test_model_usage_middleware_rewrites_sse_usage_chunk_with_rate_metrics(monkeypatch):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(middlewares.RequestTimeMiddleware)

    usage_chunk = {
        "id": "chatcmpl-stream",
        "created": 0,
        "model": "qwen3",
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    sse = f"data: {json.dumps(usage_chunk)}\n\ndata: [DONE]\n\n"

    @app.post("/v1/chat/completions")
    async def infer(request: Request):
        request.state.stream = True
        request.state.user = _USER
        request.state.model = SimpleNamespace(id=42, name="qwen3")
        return StreamingResponse(iter([sse]), media_type="text/event-stream")

    response = TestClient(app).post("/v1/chat/completions")
    assert response.status_code == 200
    data_line = response.text.split("\n\n")[0].removeprefix("data: ")
    parsed = json.loads(data_line)
    assert "time_to_first_token_ms" in parsed["usage"]
    assert "time_per_output_token_ms" in parsed["usage"]
    assert "tokens_per_second" in parsed["usage"]
    collect.assert_awaited_once()


@pytest.mark.parametrize("status_code", [400, 502])
def test_model_usage_middleware_passes_non_200_through_without_recording(
    monkeypatch, status_code
):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)

    @app.post("/v1/chat/completions")
    async def fail():
        return JSONResponse({"error": "upstream failed"}, status_code=status_code)

    response = TestClient(app).post("/v1/chat/completions")
    assert response.status_code == status_code
    assert response.json() == {"error": "upstream failed"}
    collect.assert_not_awaited()


def test_model_usage_middleware_records_non_json_audio_speech_response(monkeypatch):
    from gpustack.schemas.model_usage import OperationEnum
    from fastapi.responses import Response

    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)
    app = FastAPI()
    app.add_middleware(middlewares.ModelUsageMiddleware)
    app.add_middleware(middlewares.RequestTimeMiddleware)

    @app.post("/v1/audio/speech")
    async def tts(request: Request):
        request.state.user = _USER
        request.state.model = SimpleNamespace(id=9, name="tts-model")
        return Response(content=b"ID3-audio-bytes", media_type="audio/mpeg")

    response = TestClient(app).post("/v1/audio/speech")
    assert response.status_code == 200
    assert response.content == b"ID3-audio-bytes"
    collect.assert_awaited_once()
    (metric,) = collect.await_args.args[0]
    assert metric.operation == OperationEnum.AUDIO_SPEECH
    assert (metric.input_token, metric.output_token) == (0, 0)


@pytest.mark.asyncio
async def test_model_usage_middleware_skips_usage_when_content_type_missing(
    monkeypatch,
):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)

    async def inner(scope, receive, send):
        scope["state"]["user"] = _USER
        scope["state"]["model"] = SimpleNamespace(id=9, name="tts-model")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"raw", "more_body": False})

    sent = []

    async def send(message):
        sent.append(message)

    app = middlewares.RequestTimeMiddleware(middlewares.ModelUsageMiddleware(inner))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/audio/speech",
        "headers": [],
    }
    await app(scope, AsyncMock(), send)

    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    assert sent[1]["body"] == b"raw"
    collect.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_streaming_body_error_returns_structured_500_when_headers_buffered(
    caplog,
):
    """When ModelUsageMiddleware wraps RequestTimeMiddleware (as in app.py) and
    holds a non-streaming 200 start message, an error during body production
    must still produce RequestTimeMiddleware's structured JSON 500 and error log."""

    async def failing_body(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": b'{"par', "more_body": True})
        raise RuntimeError("backend failed mid-body")

    sent = []

    async def send(message):
        sent.append(message)

    app = middlewares.ModelUsageMiddleware(
        middlewares.RequestTimeMiddleware(failing_body)
    )
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
    }
    with caplog.at_level("ERROR", logger=middlewares.__name__):
        await app(scope, AsyncMock(), send)

    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    assert sent[0]["status"] == 500
    body = json.loads(sent[1]["body"])
    assert body["code"] == 500
    assert "backend failed mid-body" in body["message"]
    assert "POST /v1/chat/completions" in caplog.text


@pytest.mark.asyncio
async def test_model_usage_middleware_flushes_start_before_pathsend(monkeypatch):
    collect = AsyncMock()
    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", collect)

    async def send_file(scope, receive, send):
        scope["state"]["user"] = _USER
        scope["state"]["model"] = SimpleNamespace(id=9, name="tts-model")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"audio/mpeg")],
            }
        )
        await send({"type": "http.response.pathsend", "path": "/tmp/audio.mp3"})

    sent = []

    async def send(message):
        sent.append(message)

    app = middlewares.RequestTimeMiddleware(middlewares.ModelUsageMiddleware(send_file))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/audio/speech",
        "headers": [],
    }
    await app(scope, AsyncMock(), send)

    assert [m["type"] for m in sent] == [
        "http.response.start",
        "http.response.pathsend",
    ]
    collect.assert_awaited_once()
