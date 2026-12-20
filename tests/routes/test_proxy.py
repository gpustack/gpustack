import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlencode

import aiohttp
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
from multidict import CIMultiDict

import gpustack.routes.proxy as proxy_module
from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.routes.proxy import (
    canonicalize_hf_url,
    match_proxy_rule,
    may_attach_hf_token,
    process_headers,
    proxy_rule_header_func,
    router,
)
from gpustack.schemas.principals import OrgRole
from gpustack.schemas.users import User


def make_user(is_admin: bool = False) -> User:
    return User(username="alice", is_admin=is_admin)


def make_tenant_context(
    is_platform_admin: bool = False, org_role=None
) -> TenantContext:
    return TenantContext(
        user=make_user(is_admin=is_platform_admin),
        is_platform_admin=is_platform_admin,
        current_principal_id=None,
        org_role=org_role,
    )


@pytest.fixture
def app(monkeypatch):
    app = FastAPI()
    register_handlers(app)
    app.include_router(router, prefix="/proxy")
    # The role of the caller is scenario-specific; every test that cares
    # overrides these again.
    app.dependency_overrides[get_current_user] = lambda: make_user(is_admin=True)
    app.dependency_overrides[get_tenant_context] = lambda: make_tenant_context()

    captured = {}

    async def fake_proxy_to(request, url, header_func=None):
        captured["url"] = url
        headers = process_headers(request.headers)
        if header_func is not None:
            headers = header_func(headers)
        captured["headers"] = headers
        return JSONResponse({})

    monkeypatch.setattr(proxy_module, "proxy_to", fake_proxy_to)
    app.state.captured = captured
    return app


@pytest.fixture
def client(app):
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def stub_global_config(monkeypatch, token):
    config = type("Config", (), {"huggingface_token": token})()
    monkeypatch.setattr(proxy_module, "get_global_config", lambda: config)


@pytest.mark.asyncio
async def test_proxy_allows_read_only_huggingface_paths(client):
    for url in [
        "https://huggingface.co/api/models?search=llama&limit=10",
        "https://huggingface.co/api/models/meta-llama/Llama-3-8b",
        "https://huggingface.co/api/models/meta-llama/Llama-3-8b/tree/main",
        "https://huggingface.co/meta-llama/Llama-3-8b/resolve/main/config.json",
    ]:
        response = await client.get("/proxy", params={"url": url})
        assert response.status_code == 200, url


@pytest.mark.asyncio
async def test_proxy_denies_path_traversal_variants(client):
    for url in [
        "https://huggingface.co/api/models/%2e%2e/whoami-v2",
        "https://huggingface.co/api/models/../whoami-v2",
        "https://huggingface.co/api/models/%2E%2E%2Fwhoami-v2",
        "https://huggingface.co/api/models/..",
    ]:
        response = await client.get("/proxy", params={"url": url})
        assert response.status_code == 403, url


@pytest.mark.asyncio
async def test_proxy_denies_huggingface_write_and_identity_paths(client):
    for method, url in [
        ("POST", "https://huggingface.co/api/repos/create"),
        ("DELETE", "https://huggingface.co/api/repos/delete"),
        ("PUT", "https://huggingface.co/api/models/x"),
        ("GET", "https://huggingface.co/api/whoami-v2"),
        ("POST", "https://huggingface.co/api/settings"),
    ]:
        response = await client.request(method, "/proxy", params={"url": url})
        assert response.status_code == 403, (method, url)


@pytest.mark.asyncio
async def test_proxy_denies_lookalike_hosts(client):
    for url in [
        "https://huggingface.co.evil.io/api/models",
        "https://evilhuggingface.co/api/models",
        "https://modelscope.cn/api/v1/dolphin/models",
    ]:
        response = await client.put("/proxy", params={"url": url})
        assert response.status_code == 403, url


@pytest.mark.asyncio
async def test_proxy_denies_malformed_urls(client, monkeypatch):
    # urlparse raises ValueError only when the malformed component is read
    # (bracketed host without closing bracket, non-numeric port); the rule
    # matcher turns that into "no rule" -> 403, never a 500.
    monkeypatch.setattr(proxy_module, "HF_ENDPOINT", "https://hf-mirror.com")
    for url in [
        "https://[invalid/api/models",
        "https://hf-mirror.com:invalid/api/models",
    ]:
        response = await client.get("/proxy", params={"url": url})
        assert response.status_code == 403, url


@pytest.mark.asyncio
async def test_proxy_allows_modelscope_search_put(client):
    response = await client.put(
        "/proxy",
        params={"url": "https://www.modelscope.cn/api/v1/dolphin/models"},
        json={"Name": "llama", "PageSize": 10},
    )
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_proxy_allows_modelscope_read_paths(client):
    for url in [
        "https://modelscope.cn/api/v1/models/LLM-research/meta-Llama-3-8B",
        "https://modelscope.cn/api/v1/models/LLM-research/meta-Llama-3-8B/repo/files?Revision=master",
        "https://modelscope.cn/LLM-research/meta-Llama-3-8B/resolve/master/config.json",
    ]:
        response = await client.get("/proxy", params={"url": url})
        assert response.status_code == 200, url


@pytest.mark.asyncio
async def test_proxy_token_only_on_huggingface_rules(client, app, monkeypatch):
    stub_global_config(monkeypatch, "hf_SERVER_TOKEN")

    response = await client.get(
        "/proxy", params={"url": "https://huggingface.co/api/models"}
    )
    assert response.status_code == 200
    assert app.state.captured["headers"]["Authorization"] == "Bearer hf_SERVER_TOKEN"

    response = await client.put(
        "/proxy", params={"url": "https://www.modelscope.cn/api/v1/dolphin/models"}
    )
    assert response.status_code == 200
    assert "Authorization" not in app.state.captured["headers"]


@pytest.mark.asyncio
async def test_proxy_token_reserved_for_admin_and_org_owner(app, client, monkeypatch):
    stub_global_config(monkeypatch, "hf_SERVER_TOKEN")
    url = "https://huggingface.co/org/private-repo/resolve/main/config.json"

    def as_caller(user, ctx):
        app.dependency_overrides[get_current_user] = lambda: user
        app.dependency_overrides[get_tenant_context] = lambda: ctx

    # A plain member must not spend the server token on private repos:
    # the request still goes out, but anonymously.
    as_caller(make_user(is_admin=False), make_tenant_context(org_role=OrgRole.MEMBER))
    response = await client.get("/proxy", params={"url": url})
    assert response.status_code == 200
    assert "Authorization" not in app.state.captured["headers"]

    # An Org owner and a platform admin may.
    as_caller(make_user(is_admin=False), make_tenant_context(org_role=OrgRole.OWNER))
    response = await client.get("/proxy", params={"url": url})
    assert response.status_code == 200
    assert app.state.captured["headers"]["Authorization"] == "Bearer hf_SERVER_TOKEN"

    as_caller(make_user(is_admin=True), make_tenant_context())
    response = await client.get("/proxy", params={"url": url})
    assert response.status_code == 200
    assert app.state.captured["headers"]["Authorization"] == "Bearer hf_SERVER_TOKEN"


@pytest.mark.parametrize(
    "user,ctx,expected",
    [
        (make_user(is_admin=True), make_tenant_context(), True),
        (make_user(is_admin=False), make_tenant_context(is_platform_admin=True), True),
        (make_user(is_admin=False), make_tenant_context(org_role=OrgRole.OWNER), True),
        (
            make_user(is_admin=False),
            make_tenant_context(org_role=OrgRole.MEMBER),
            False,
        ),
        (make_user(is_admin=False), make_tenant_context(), False),
        (make_user(is_admin=False), None, False),
    ],
)
def test_may_attach_hf_token(user, ctx, expected):
    assert may_attach_hf_token(user, ctx) is expected


@pytest.mark.asyncio
async def test_proxy_strips_caller_credentials(client, app, monkeypatch):
    stub_global_config(monkeypatch, None)

    await client.get(
        "/proxy",
        params={"url": "https://modelscope.cn/api/v1/models/some/model"},
        headers={"Authorization": "Bearer user-token", "X-API-Key": "user-key"},
    )
    headers = app.state.captured["headers"]
    assert "Authorization" not in headers
    assert "X-API-Key" not in headers and "x-api-key" not in headers


@pytest.mark.parametrize(
    "endpoint,url,expected",
    [
        # No mirror configured: URL unchanged.
        (
            None,
            "https://huggingface.co/api/models?search=x",
            "https://huggingface.co/api/models?search=x",
        ),
        # Plain mirror host.
        (
            "https://hf-mirror.com",
            "https://hf-mirror.com/api/models",
            "https://huggingface.co/api/models",
        ),
        # Internal mirror with scheme and port.
        (
            "http://10.0.0.1:8080",
            "http://10.0.0.1:8080/org/repo/resolve/main/config.json",
            "https://huggingface.co/org/repo/resolve/main/config.json",
        ),
        # Path-prefixed mirror: prefix stripped on path-segment boundary.
        (
            "https://example.com/hf",
            "https://example.com/hf/api/models",
            "https://huggingface.co/api/models",
        ),
        # Same host but outside the prefix: not canonicalized.
        (
            "https://example.com/hf",
            "https://example.com/other/api/models",
            "https://example.com/other/api/models",
        ),
        # Lookalike host is never canonicalized.
        (
            "https://hf-mirror.com",
            "https://hf-mirror.com.evil.io/api/models",
            "https://hf-mirror.com.evil.io/api/models",
        ),
    ],
)
def test_canonicalize_hf_url(monkeypatch, endpoint, url, expected):
    monkeypatch.setattr(proxy_module, "HF_ENDPOINT", endpoint)
    assert canonicalize_hf_url(url) == expected


@pytest.mark.parametrize(
    "endpoint,method,url,allowed",
    [
        ("https://hf-mirror.com", "GET", "https://hf-mirror.com/api/models", True),
        (
            "https://hf-mirror.com",
            "GET",
            "https://hf-mirror.com/api/repos/create",
            False,
        ),
        ("https://hf-mirror.com", "POST", "https://hf-mirror.com/api/models", False),
        (
            "https://hf-mirror.com",
            "GET",
            "https://hf-mirror.com/org/repo/resolve/main/config.json",
            True,
        ),
        (
            "https://hf-mirror.com",
            "PUT",
            "https://hf-mirror.com/api/v1/dolphin/models",
            False,
        ),
        # A caller naming the mirror host directly gets the same rules as the
        # rewritten huggingface.co URL — mirrors are never more permissive.
        (
            "https://example.com/hf",
            "POST",
            "https://example.com/hf/api/repos/create",
            False,
        ),
    ],
)
def test_mirror_urls_follow_huggingface_rules(
    monkeypatch, endpoint, method, url, allowed
):
    monkeypatch.setattr(proxy_module, "HF_ENDPOINT", endpoint)
    rule = match_proxy_rule(method, url)
    assert (rule is not None) == allowed


@pytest.mark.parametrize(
    "endpoint,url,allowed",
    [
        # The port is part of the mirror origin: the same host on another
        # port is a different service and must not receive the server token.
        ("http://10.0.0.1:8080", "http://10.0.0.1:9000/api/models", False),
        ("http://10.0.0.1:8080", "http://10.0.0.1:8080/api/models", True),
        # Default ports are equivalent to their omitted form.
        ("https://hf-mirror.com", "https://hf-mirror.com:443/api/models", True),
        ("https://hf-mirror.com", "https://hf-mirror.com:8443/api/models", False),
    ],
)
def test_mirror_port_is_part_of_origin(monkeypatch, endpoint, url, allowed):
    monkeypatch.setattr(proxy_module, "HF_ENDPOINT", endpoint)
    rule = match_proxy_rule("GET", url)
    assert (rule is not None) == allowed


def test_proxy_rule_header_func_variants(monkeypatch):
    stub_global_config(monkeypatch, "hf_T")

    headers = proxy_rule_header_func(True, {"Accept": "application/json"})
    assert headers["Authorization"] == "Bearer hf_T"

    headers = proxy_rule_header_func(False, {"Authorization": "Bearer x"})
    assert "Authorization" not in headers


SHARD_URL = (
    "https://huggingface.co/org/repo/resolve/main/model-00001-of-00004.safetensors"
)


class FakeUpstreamResponse:
    """aiohttp.ClientResponse stand-in whose body comes from an async generator."""

    def __init__(self, body):
        self.status = 200
        self.headers = CIMultiDict({"Content-Type": "application/octet-stream"})
        self.content = SimpleNamespace(iter_any=body)
        self.close = Mock()

    async def read(self):
        return b"".join([chunk async for chunk in self.content.iter_any()])


class FakeRequestContext:
    """Like aiohttp's request(): awaitable and usable with ``async with``."""

    def __init__(self, outcome):
        self._outcome = outcome

    async def _result(self):
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome

    def __await__(self):
        return self._result().__await__()

    async def __aenter__(self):
        return await self._result()

    async def __aexit__(self, *exc_info):
        self._outcome.close()


class FakeClientSession:
    def __init__(self, outcome):
        self._outcome = outcome
        self.close = AsyncMock()

    def request(self, **kwargs):
        return FakeRequestContext(self._outcome)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        await self.close()


def streaming_app(monkeypatch, session: FakeClientSession) -> FastAPI:
    stub_global_config(monkeypatch, None)
    monkeypatch.setattr(proxy_module.aiohttp, "ClientSession", lambda **kwargs: session)
    app = FastAPI()
    app.include_router(router, prefix="/proxy")
    app.dependency_overrides[get_current_user] = lambda: make_user(is_admin=True)
    app.dependency_overrides[get_tenant_context] = lambda: make_tenant_context()
    return app


async def call_proxy(app: FastAPI, send, disconnect: asyncio.Event):
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/proxy",
        "raw_path": b"/proxy",
        "root_path": "",
        "query_string": urlencode({"url": SHARD_URL}).encode(),
        "headers": [],
    }
    await asyncio.wait_for(app(scope, receive, send), 2)


@pytest.mark.asyncio
async def test_proxy_streams_upstream_body_without_buffering(monkeypatch):
    client_got_first_chunk = asyncio.Event()

    async def body():
        yield b"first-"
        # The rest of the shard only arrives once the client holds the first
        # chunk, so buffering the whole body before responding never finishes.
        await client_got_first_chunk.wait()
        yield b"second"

    upstream = FakeUpstreamResponse(body)
    session = FakeClientSession(upstream)
    messages = []

    async def send(message):
        messages.append(message)
        if message.get("body"):
            client_got_first_chunk.set()

    await call_proxy(streaming_app(monkeypatch, session), send, asyncio.Event())

    assert messages[0]["status"] == 200
    assert (b"content-type", b"application/octet-stream") in messages[0]["headers"]
    assert b"".join(m.get("body", b"") for m in messages[1:]) == b"first-second"
    upstream.close.assert_called_once()
    session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_proxy_closes_upstream_when_client_disconnects(monkeypatch):
    disconnect = asyncio.Event()

    async def body():
        yield b"first-"
        # The upstream never finishes; only the client leaving ends it.
        await asyncio.Event().wait()

    upstream = FakeUpstreamResponse(body)
    session = FakeClientSession(upstream)

    async def send(message):
        if message.get("body"):
            disconnect.set()

    await call_proxy(streaming_app(monkeypatch, session), send, disconnect)

    upstream.close.assert_called_once()
    session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_proxy_upstream_failure_returns_500_and_closes_session(monkeypatch):
    session = FakeClientSession(aiohttp.ClientConnectionError("refused"))
    app = streaming_app(monkeypatch, session)
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")

    response = await client.get("/proxy", params={"url": SHARD_URL})

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to proxy the request."}
    session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_proxy_unencodable_upstream_header_returns_500_and_closes(monkeypatch):
    async def body():
        yield b"never-sent"

    upstream = FakeUpstreamResponse(body)
    # aiohttp decodes header bytes as UTF-8, which Starlette cannot encode
    # back into a Latin-1 response header.
    upstream.headers["Content-Disposition"] = 'attachment; filename="模型.bin"'
    session = FakeClientSession(upstream)
    app = streaming_app(monkeypatch, session)
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")

    response = await client.get("/proxy", params={"url": SHARD_URL})

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to proxy the request."}
    upstream.close.assert_called_once()
    session.close.assert_awaited_once()
