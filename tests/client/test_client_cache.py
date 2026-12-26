from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.api.exceptions import ServiceUnavailableException
from gpustack.client import generated_clientset

CLIENT_CLASSES = [
    value
    for name, value in vars(generated_clientset).items()
    if name.endswith('Client') and name != 'HTTPClient'
]


def _listing(transport, items=()):
    """Answer the full listing a watch reads once its stream is up."""
    transport.get_async_httpx_client.return_value.get = AsyncMock(
        return_value=MagicMock(
            status_code=200,
            json=MagicMock(
                return_value={
                    'items': list(items),
                    'pagination': {
                        'page': 1,
                        'perPage': max(len(items), 100),
                        'total': len(items),
                        'totalPage': 1 if items else 0,
                    },
                }
            ),
        )
    )


@pytest.mark.parametrize('client_class', CLIENT_CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('watching', [False, True])
@pytest.mark.parametrize('present', [False, True])
def test_strict_cache_lookup_never_requests_http(
    client_class, enabled, watching, present
):
    transport = MagicMock()
    client = client_class(transport, enable_cache=enabled)
    item = SimpleNamespace(id=7)
    client._watch_started = watching
    client._cache = {7: item} if present else {}

    if enabled and watching:
        assert client.get_cached(7) is (item if present else None)
    else:
        with pytest.raises(ServiceUnavailableException):
            client.get_cached(7)
    transport.get_httpx_client.assert_not_called()
    transport.get_async_httpx_client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('client_class', CLIENT_CLASSES, ids=lambda cls: cls.__name__)
async def test_disconnected_watch_invalidates_strict_cache(client_class):
    transport = MagicMock()
    client = client_class(transport)
    stale = SimpleNamespace(id=7)
    client._watch_started = True
    client._cache = {7: stale}

    async def lines():
        assert client.get_cached(7) is None
        yield ''

    _listing(transport)
    response = transport.get_async_httpx_client.return_value.stream.return_value
    response.__aenter__.return_value.status_code = 200
    response.__aenter__.return_value.aiter_lines = lines
    with pytest.raises(ConnectionError, match='closed'):
        await client.awatch()

    with pytest.raises(ServiceUnavailableException):
        client.get_cached(7)
    assert client._cache == {}
    transport.get_httpx_client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('client_class', CLIENT_CLASSES, ids=lambda cls: cls.__name__)
async def test_a_watch_whose_response_never_starts_gives_up(client_class, monkeypatch):
    """A connection accepted on behalf of a Server that never answers ends the
    watch, so the caller reconnects instead of waiting forever."""
    import asyncio
    import importlib

    from gpustack.client.generated_http_client import HTTPClient

    module = importlib.import_module(client_class.awatch.__module__)
    monkeypatch.setattr(module, 'WATCH_IDLE_TIMEOUT_SECONDS', 0.3, raising=False)
    accepted = []

    async def silent(reader, writer):
        accepted.append(writer)
        await reader.read()

    server = await asyncio.start_server(silent, '127.0.0.1', 0)
    port = server.sockets[0].getsockname()[1]
    client = client_class(HTTPClient(base_url=f'http://127.0.0.1:{port}'))
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(client.awatch(), timeout=5)
    finally:
        for writer in accepted:
            writer.close()
        server.close()
        await server.wait_closed()
    assert loop.time() - started < 3
    assert accepted
    assert not client._watch_started
