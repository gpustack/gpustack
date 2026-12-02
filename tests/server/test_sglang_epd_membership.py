from contextlib import asynccontextmanager

import pytest

from gpustack.server.sglang_epd import reconcile_encoder_registry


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
