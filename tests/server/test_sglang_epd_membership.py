from contextlib import asynccontextmanager

import pytest

from gpustack.server.pd.sglang_epd import reconcile_encoder_registry


class Registry:
    def __init__(self, urls=(), *, admit=True):
        self.urls = set(urls)
        self.calls = []
        self.admit = admit

    @asynccontextmanager
    async def request(self, method, url, **kwargs):
        self.calls.append((method, url.rsplit('/', 1)[-1], kwargs.get('json')))
        payload = kwargs.get('json') or {}
        if method == 'POST' and self.admit:
            self.urls.add(payload['url'])
        elif method == 'DELETE':
            self.urls.discard(payload['url'])
        yield self

    status = 200

    async def json(self):
        return {'encoder_urls': sorted(self.urls)}

    def raise_for_status(self):
        pass


@pytest.mark.asyncio
async def test_prefill_registry_converges_with_restarted_encoder():
    new = 'http://10.2.0.2:8765'
    old = 'http://10.2.0.2:7654'
    registry = Registry([old])
    assert await reconcile_encoder_registry(registry, 'http://prefill:8997', {new})
    assert registry.urls == {new}
    assert registry.calls == [
        ('GET', 'list_encoder_urls', None),
        ('DELETE', 'unregister_encoder_url', {'url': old}),
        ('POST', 'register_encoder_url', {'url': new}),
        ('GET', 'list_encoder_urls', None),
    ]


@pytest.mark.asyncio
async def test_prefill_registry_must_report_the_expected_encoder():
    registry = Registry(admit=False)
    assert not await reconcile_encoder_registry(
        registry, 'http://prefill:8997', {'http://encoder:7000'}
    )


def _epd_group():
    from types import SimpleNamespace

    from gpustack.schemas.models import ModelInstanceStateEnum

    model = SimpleNamespace(
        id=4301,
        name='epd',
        cluster_id=1,
        roles=[SimpleNamespace(name='router', run_command=None)],
        disaggregation=SimpleNamespace(
            mode=SimpleNamespace(value='sglang-nixl'), topology='epd'
        ),
        restart_on_error=True,
    )

    def member(role, port, member_id):
        return SimpleNamespace(
            id=member_id,
            role=role,
            port=port,
            worker_id=7,
            worker_ip='10.0.0.1',
            group_id='g',
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            deleted_at=None,
        )

    return model, [
        member('prefill', 40010, 1),
        member('decode', 40011, 2),
        member('router', 40027, 99),
    ]


@pytest.mark.asyncio
async def test_encoder_wait_still_reconciles_pd_members_and_keeps_router_streak(
    monkeypatch,
):
    from unittest.mock import AsyncMock

    from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
    from gpustack.server import controllers
    from gpustack.server.pd import (
        membership as pd_membership,
        router_membership as pd_router_membership,
        sglang_epd,
    )

    model, instances = _epd_group()
    encoder_reason = 'waiting for SGLang Encoder registration'
    monkeypatch.setattr(
        sglang_epd,
        'reconcile_sglang_encoders',
        AsyncMock(side_effect=[None, encoder_reason, encoder_reason]),
    )
    monkeypatch.setattr(
        pd_router_membership,
        'membership_policy',
        lambda *args: PDRouterMembershipUpdateEnum.DYNAMIC,
    )
    monkeypatch.setattr(
        controllers, '_router_dial', AsyncMock(return_value=('10.0.0.1', None, None))
    )
    reconcile = AsyncMock(
        side_effect=[
            pd_membership.MembershipOutcome(ok=True),
            pd_membership.MembershipOutcome(ok=False, unreadable=True),
            pd_membership.MembershipOutcome(ok=False, unreadable=True),
        ]
    )
    monkeypatch.setattr(pd_membership, 'reconcile', reconcile)

    pd_membership.forget(model.id)
    try:
        # Settled P/D membership does not hide a new Encoder wait.
        await controllers._reconcile_router_membership(None, model, instances)
        assert pd_membership.outcome_for(model.id).ok is True
        for _ in range(2):
            await controllers._reconcile_router_membership(None, model, instances)
        assert reconcile.await_count == 3
        outcome = pd_membership.outcome_for(model.id)
        assert outcome.ok is False
        assert outcome.retry_encoder_registration is True
        assert outcome.reason.startswith(encoder_reason)
        assert outcome.unreadable is True
        assert outcome.unreadable_router_ids == [99]
        assert pd_membership._unreadable[model.id] == {99: 2}
    finally:
        pd_membership.forget(model.id)


@pytest.mark.asyncio
async def test_encoder_registry_sends_the_hop_credential_through_a_plain_http_proxy():
    import asyncio
    import json

    import aiohttp

    received = []
    body = json.dumps({'encoder_urls': ['http://10.2.0.2:8765']}).encode()

    async def proxy(reader, writer):
        received.append((await reader.readuntil(b'\r\n\r\n')).decode())
        writer.write(
            b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'
            b'Content-Length: %d\r\nConnection: close\r\n\r\n' % len(body) + body
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(proxy, '127.0.0.1', 0)
    port = server.sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession() as client:
            assert await reconcile_encoder_registry(
                client,
                'http://10.0.0.9:30001',
                {'http://10.2.0.2:8765'},
                proxy=f'http://127.0.0.1:{port}',
                proxy_token='hop-token',
            )
    finally:
        server.close()
        await server.wait_closed()
    assert len(received) == 1
    assert received[0].startswith('GET http://10.0.0.9:30001/list_encoder_urls ')
    assert 'Proxy-Authorization: Bearer hop-token' in received[0]


@pytest.mark.asyncio
async def test_sglang_epd_reconcile_batches_prefill_worker_lookup(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from gpustack.schemas.models import ModelInstanceStateEnum, PortBand
    from gpustack.schemas.pd_modes import PDRouterMembershipUpdateEnum
    from gpustack.server import controllers
    from gpustack.server.pd import (
        membership as pd_membership,
        router_membership as pd_router_membership,
        sglang_epd,
    )

    model, instances = _epd_group()
    extra_prefill = SimpleNamespace(
        id=22,
        group_id='g1',
        role='prefill',
        state=ModelInstanceStateEnum.RUNNING,
        worker_id=20,
        worker_ip='10.0.0.20',
        port=30002,
        named_ports={'encoder_bootstrap': PortBand(base=30012)},
        draining_since=None,
    )
    instances = [*instances, extra_prefill]

    worker1 = SimpleNamespace(
        id=7,
        token='tok-7',
        get_proxy_address=lambda: None,
        get_dial_address=lambda: '10.1.0.7',
    )
    worker2 = SimpleNamespace(
        id=20,
        token='tok-20',
        get_proxy_address=lambda: 'http://127.0.0.1:8080',
        get_dial_address=lambda: '10.1.0.20',
    )
    session = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(all=lambda: [worker1, worker2]))
    )
    one_by_id = AsyncMock(side_effect=AssertionError('should not query per prefill'))
    monkeypatch.setattr(controllers.Worker, 'one_by_id', one_by_id)

    dialed = []

    async def fake_reconcile_sglang_encoders(sess, mdl, insts, dial):
        for inst in insts:
            if inst.role == 'prefill':
                dialed.append(await dial(sess, inst))
        return None

    monkeypatch.setattr(
        sglang_epd, 'reconcile_sglang_encoders', fake_reconcile_sglang_encoders
    )
    monkeypatch.setattr(
        pd_router_membership,
        'membership_policy',
        lambda *args: PDRouterMembershipUpdateEnum.DYNAMIC,
    )
    monkeypatch.setattr(
        pd_membership,
        'reconcile',
        AsyncMock(return_value=pd_membership.MembershipOutcome(ok=True)),
    )
    monkeypatch.setattr(controllers, '_router_dial', controllers._router_dial)
    monkeypatch.setattr(
        controllers,
        '_reconcile_dynamic_router_membership',
        AsyncMock(),
    )
    monkeypatch.setattr(
        controllers,
        '_record_static_router_membership',
        AsyncMock(),
    )
    # Trigger only the SGLang EPD batch-load + dial path.
    await controllers._reconcile_router_membership(session, model, instances)

    assert session.exec.await_count == 1
    assert one_by_id.await_count == 0
    assert dialed == [
        ('10.1.0.7', None, None),
        ('10.0.0.20', 'http://127.0.0.1:8080', 'tok-20'),
    ]


@pytest.mark.asyncio
async def test_prefill_registry_mismatch_logs_warning(caplog):
    import logging

    registry = Registry(admit=False)
    with caplog.at_level(logging.WARNING, logger='gpustack.server.pd.sglang_epd'):
        ok = await reconcile_encoder_registry(
            registry, 'http://prefill:8997', {'http://encoder:7000'}
        )
    assert not ok
    assert any(
        'http://prefill:8997' in record.message and 'mismatch' in record.message.lower()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_reconcile_sglang_encoders_logs_prefill_errors(monkeypatch, caplog):
    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import aiohttp

    from gpustack.schemas.models import ModelInstanceStateEnum, PortBand
    from gpustack.server.pd import sglang_epd

    model = SimpleNamespace(id=1, cluster_id=1)
    instances = [
        SimpleNamespace(
            id=1,
            role='encoder',
            port=7000,
            worker_id=7,
            worker_ip='10.0.0.2',
            group_id='g',
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            deleted_at=None,
        ),
        SimpleNamespace(
            id=2,
            role='prefill',
            port=8000,
            named_ports={'encoder_bootstrap': PortBand(base=8997)},
            worker_id=8,
            worker_ip='10.0.0.3',
            group_id='g',
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            deleted_at=None,
        ),
    ]
    monkeypatch.setattr(
        sglang_epd,
        'router_worker_ips',
        AsyncMock(return_value={7: '10.0.0.2', 8: '10.0.0.3'}),
    )
    monkeypatch.setattr(
        sglang_epd,
        'reconcile_encoder_registry',
        AsyncMock(side_effect=aiohttp.ClientConnectionError('connection refused')),
    )

    with caplog.at_level(logging.WARNING, logger='gpustack.server.pd.sglang_epd'):
        reason = await sglang_epd.reconcile_sglang_encoders(
            None, model, instances, AsyncMock(return_value=('10.0.0.3', None, None))
        )

    assert reason == 'waiting for SGLang Encoder registration'
    assert any(
        'http://10.0.0.3:8997' in record.message
        and 'ClientConnectionError' in record.message
        and 'connection refused' in record.message
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_reconcile_sglang_encoders_blocks_hostname_resolving_to_loopback(
    monkeypatch,
):
    import socket
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from aiohttp import web

    from gpustack.schemas.models import ModelInstanceStateEnum, PortBand
    from gpustack.server.pd import sglang_epd
    from gpustack.utils.url_security import SafeWorkerResolver

    hit = False

    async def handler(_request):
        nonlocal hit
        hit = True
        return web.json_response({'encoder_urls': []})

    app = web.Application()
    app.router.add_get('/list_encoder_urls', handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    loopback_port = site._server.sockets[0].getsockname()[1]

    class _LoopbackResolver:
        async def resolve(self, host, port=0, family=socket.AF_INET):
            return [
                {
                    'hostname': host,
                    'host': '127.0.0.1',
                    'port': port,
                    'family': socket.AF_INET,
                    'proto': 0,
                    'flags': 0,
                }
            ]

        async def close(self):
            return None

    import aiohttp

    monkeypatch.setattr(
        sglang_epd,
        'create_worker_tcp_connector',
        lambda **kwargs: aiohttp.TCPConnector(
            resolver=SafeWorkerResolver(resolver=_LoopbackResolver()),
            use_dns_cache=False,
            **kwargs,
        ),
    )

    model = SimpleNamespace(id=1, cluster_id=1)
    instances = [
        SimpleNamespace(
            id=1,
            role='encoder',
            port=7000,
            worker_id=7,
            worker_ip='10.0.0.2',
            group_id='g',
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            deleted_at=None,
        ),
        SimpleNamespace(
            id=2,
            role='prefill',
            port=8000,
            named_ports={'encoder_bootstrap': PortBand(base=loopback_port)},
            worker_id=8,
            worker_ip='10.0.0.3',
            group_id='g',
            state=ModelInstanceStateEnum.RUNNING,
            draining_since=None,
            deleted_at=None,
        ),
    ]
    monkeypatch.setattr(
        sglang_epd,
        'router_worker_ips',
        AsyncMock(return_value={7: '10.0.0.2', 8: '10.0.0.3'}),
    )

    try:
        reason = await sglang_epd.reconcile_sglang_encoders(
            None,
            model,
            instances,
            AsyncMock(return_value=('evil-prefill.example', None, None)),
        )
        assert reason == 'waiting for SGLang Encoder registration'
        assert hit is False
    finally:
        await runner.cleanup()
