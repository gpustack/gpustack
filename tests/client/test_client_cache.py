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


def test_a_workers_own_report_reaches_its_cache_before_the_watch_returns_it():
    """The gateway learns of a replica turning RUNNING through the Server and
    may send requests before the watch brings the same change back; the
    Worker's cache already holds what the Server accepted from it."""
    from datetime import datetime, timedelta, timezone

    from gpustack.client.model_instance_client import ModelInstanceClient
    from gpustack.schemas.models import (
        ModelInstancePublic,
        ModelInstanceStateEnum,
        ModelInstanceUpdate,
    )
    from gpustack.utils.model_instance_workers import (
        ModelInstanceTarget,
        resolve_model_instance_endpoint,
    )

    now = datetime.now(timezone.utc)

    def replica(state, updated_at, id=1744):
        return ModelInstancePublic(
            id=id,
            name='r01-90raz',
            model_id=185,
            model_name='r01',
            source='huggingface',
            huggingface_repo_id='org/m',
            cluster_id=1,
            worker_id=3,
            worker_ip='10.0.0.1',
            port=47004,
            ports=[47004],
            state=state,
            created_at=now - timedelta(seconds=30),
            updated_at=updated_at,
        )

    transport = MagicMock()
    client = ModelInstanceClient(transport)
    client._watch_started = True
    client._cache = {1744: replica(ModelInstanceStateEnum.STARTING, now)}
    running = replica(ModelInstanceStateEnum.RUNNING, now + timedelta(seconds=1))
    response = transport.get_httpx_client.return_value.put.return_value
    response.status_code = 200
    response.json.return_value = running.model_dump(mode='json')

    client.update(1744, ModelInstanceUpdate(**running.model_dump()))

    endpoint = resolve_model_instance_endpoint(
        client.get_cached(1744), ModelInstanceTarget(185, 1744), worker_id=3
    )
    assert endpoint.port == 47004

    newer = replica(ModelInstanceStateEnum.RUNNING, now + timedelta(seconds=5))
    client._cache[1744] = newer
    client.update(1744, ModelInstanceUpdate(**running.model_dump()))
    assert client.get_cached(1744) is newer

    del client._cache[1744]
    client.update(1744, ModelInstanceUpdate(**running.model_dump()))
    assert client.get_cached(1744) is None


def test_a_report_is_remembered_whether_or_not_its_timestamp_carries_a_zone():
    """The watch cache and the update response may disagree on whether
    ``updated_at`` carries a timezone; both are UTC, and the Worker's report
    must neither fail nor be dropped over it."""
    from datetime import datetime, timedelta, timezone

    from gpustack.client.model_instance_client import ModelInstanceClient
    from gpustack.schemas.models import (
        ModelInstancePublic,
        ModelInstanceStateEnum,
        ModelInstanceUpdate,
    )

    aware = datetime.now(timezone.utc)
    naive = aware.replace(tzinfo=None)

    def replica(state, updated_at):
        return ModelInstancePublic(
            id=1878,
            name='z0-abcde',
            model_id=201,
            model_name='z0',
            source='huggingface',
            huggingface_repo_id='org/m',
            cluster_id=1,
            worker_id=3,
            state=state,
            created_at=aware - timedelta(seconds=30),
            updated_at=updated_at,
        )

    for cached_at, reported_at in (
        (aware, naive + timedelta(seconds=1)),
        (naive, aware + timedelta(seconds=1)),
    ):
        transport = MagicMock()
        client = ModelInstanceClient(transport)
        client._watch_started = True
        client._cache = {1878: replica(ModelInstanceStateEnum.STARTING, cached_at)}
        running = replica(ModelInstanceStateEnum.RUNNING, reported_at)
        response = transport.get_httpx_client.return_value.put.return_value
        response.status_code = 200
        response.json.return_value = running.model_dump(mode='json')

        client.update(1878, ModelInstanceUpdate(**running.model_dump()))

        assert client.get_cached(1878).state == ModelInstanceStateEnum.RUNNING


@pytest.mark.asyncio
async def test_a_slow_callback_does_not_keep_the_rest_of_a_replay_out_of_the_cache():
    """A reconnect replays every replica, and the callback may spend seconds
    starting one of them. The cache says it is authoritative from the start,
    so a replica still waiting in the stream behind that callback would be
    answered as missing; it is in the cache as soon as it arrives."""
    import asyncio
    import json
    from datetime import datetime, timezone

    from gpustack.client.model_instance_client import ModelInstanceClient
    from gpustack.schemas.models import ModelInstancePublic, ModelInstanceStateEnum

    now = datetime.now(timezone.utc)

    def replica(id, state):
        return ModelInstancePublic(
            id=id,
            name=f'm{id}',
            model_id=id,
            model_name=f'm{id}',
            source='huggingface',
            huggingface_repo_id='org/m',
            cluster_id=1,
            worker_id=1,
            port=47000 + id,
            ports=[47000 + id],
            state=state,
            created_at=now,
            updated_at=now,
        ).model_dump(mode='json')

    replay = [
        replica(12, ModelInstanceStateEnum.STARTING),
        replica(30, ModelInstanceStateEnum.RUNNING),
    ]

    async def lines():
        for data in replay:
            yield json.dumps({'type': 'CREATED', 'data': data})
        await asyncio.Event().wait()

    transport = MagicMock()
    client = ModelInstanceClient(transport)
    _listing(transport)
    response = transport.get_async_httpx_client.return_value.stream.return_value
    response.__aenter__.return_value.status_code = 200
    response.__aenter__.return_value.aiter_lines = lines
    seen = []

    async def starting(event):
        # Starting the first replica takes a while; the running one behind it
        # in the replay must be found meanwhile.
        if not seen:
            for _ in range(100):
                if client.get_cached(30) is not None:
                    break
                await asyncio.sleep(0.01)
        seen.append((event.data['id'], client.get_cached(30) is not None))

    await asyncio.wait_for(
        client.awatch(callback=starting, stop_condition=lambda event: len(seen) == 2),
        timeout=5,
    )

    assert seen == [(12, True), (30, True)]


@pytest.mark.asyncio
async def test_a_reconnected_cache_answers_for_items_the_replay_has_not_reached():
    """A reconnect replays every item, which takes a moment for a few hundred
    of them. The cache must not answer "no such item" for one the replay has
    not reached yet: a running replica would be refused with a 404."""
    import asyncio
    import json
    from datetime import datetime, timezone

    from gpustack.client.model_instance_client import ModelInstanceClient
    from gpustack.schemas.models import ModelInstancePublic, ModelInstanceStateEnum

    now = datetime.now(timezone.utc)

    def replica(id):
        return ModelInstancePublic(
            id=id,
            name=f'm{id}',
            model_id=id,
            model_name=f'm{id}',
            source='huggingface',
            huggingface_repo_id='org/m',
            cluster_id=1,
            worker_id=1,
            port=47000 + id,
            ports=[47000 + id],
            state=ModelInstanceStateEnum.RUNNING,
            created_at=now,
            updated_at=now,
        ).model_dump(mode='json')

    found = []
    release = asyncio.Event()
    client = None

    async def lines():
        # The cache is consulted before the replay reaches replica 30.
        found.append(client.get_cached(30) if client._watch_started else 'api')
        yield json.dumps({'type': 'CREATED', 'data': replica(12)})
        await release.wait()

    transport = MagicMock()
    client = ModelInstanceClient(transport)
    http = transport.get_async_httpx_client.return_value
    _listing(transport, [replica(12), replica(30)])
    response = http.stream.return_value
    response.__aenter__.return_value.status_code = 200
    response.__aenter__.return_value.aiter_lines = lines

    await asyncio.wait_for(
        client.awatch(stop_condition=lambda event: True),
        timeout=5,
    )

    assert found and found[0] != 'api' and found[0] is not None
    assert found[0].id == 30
