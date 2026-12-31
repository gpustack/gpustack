"""Keep each SGLang Prefill's Encoder registry aligned with its group."""

import asyncio
import logging
from typing import Awaitable, Callable, Dict, Optional, Sequence, Set, Tuple

import aiohttp
from sqlalchemy.ext.asyncio import AsyncSession

from gpustack.schemas.models import Model, ModelInstance
from gpustack.server.pd.router_membership import router_worker_ips
from gpustack.utils.pd_router_command import router_peer_url_host
from gpustack.utils.pd_router_membership import instance_router_peers
from gpustack.utils.url_security import (
    allow_proxy_target,
    create_worker_tcp_connector,
)

logger = logging.getLogger(__name__)

ENCODER_BOOTSTRAP_PORT = 'encoder_bootstrap'
_Dial = Callable[
    [AsyncSession, ModelInstance],
    Awaitable[Tuple[Optional[str], Optional[str], Optional[str]]],
]


async def reconcile_encoder_registry(
    client: aiohttp.ClientSession,
    url: str,
    expected: Set[str],
    *,
    proxy: Optional[str] = None,
    proxy_token: Optional[str] = None,
) -> bool:
    """Change only the membership delta and verify it through read-back."""
    # Request headers, not `proxy_headers`: aiohttp sends `proxy_headers` only
    # on a CONNECT tunnel, so a plain-HTTP hop would arrive without its
    # credential. The server's forward proxy drops this hop-by-hop header
    # before forwarding, so the Prefill never sees it.
    headers = (
        {'Proxy-Authorization': f'Bearer {proxy_token}'}
        if proxy and proxy_token
        else None
    )

    async def read() -> Set[str]:
        with allow_proxy_target(proxy):
            async with client.request(
                'GET',
                f'{url}/list_encoder_urls',
                proxy=proxy,
                headers=headers,
                allow_redirects=False,
            ) as response:
                response.raise_for_status()
                body = await response.json()
        members = body.get('encoder_urls') if isinstance(body, dict) else None
        if not isinstance(members, list) or not all(
            isinstance(item, str) for item in members
        ):
            raise ValueError('Invalid SGLang Encoder registry')
        return set(members)

    current = await read()
    if current == expected:
        return True
    for method, path, changes in (
        ('DELETE', 'unregister_encoder_url', current - expected),
        ('POST', 'register_encoder_url', expected - current),
    ):
        for member in sorted(changes):
            with allow_proxy_target(proxy):
                async with client.request(
                    method,
                    f'{url}/{path}',
                    json={'url': member},
                    proxy=proxy,
                    headers=headers,
                    allow_redirects=False,
                ) as response:
                    response.raise_for_status()
    actual = await read()
    if actual != expected:
        logger.warning(
            "SGLang Prefill %s encoder registry mismatch after reconciliation: "
            "expected=%s actual=%s",
            url,
            sorted(expected),
            sorted(actual),
        )
        return False
    return True


async def reconcile_sglang_encoders(
    session: AsyncSession,
    model: Model,
    instances: Sequence[ModelInstance],
    dial: _Dial,
) -> Optional[str]:
    """Return a readiness message until each Prefill can reach a group Encoder."""
    addresses = await router_worker_ips(session, model.cluster_id)
    encoders: Dict[str, Set[str]] = {}
    prefills = []
    for instance in instances:
        group = instance.group_id
        if not group or instance.role not in ('prefill', 'encoder'):
            continue
        for ip, port, ports in instance_router_peers(
            instance, addresses, include_encoder=True
        ):
            if instance.role == 'encoder':
                encoders.setdefault(group, set()).add(
                    f'http://{router_peer_url_host(ip)}:{port}'
                )
            else:
                prefills.append((instance, ports.get(ENCODER_BOOTSTRAP_PORT)))

    if not prefills:
        return 'waiting for SGLang Prefill Encoder registry'
    timeout = aiohttp.ClientTimeout(total=3)
    routes = []
    # Resolve routing addresses before concurrent HTTP requests because a
    # SQLAlchemy session cannot be shared by concurrent queries.
    for prefill, port in prefills:
        host, proxy, proxy_token = await dial(session, prefill)
        if not port or not host:
            return 'waiting for SGLang Prefill Encoder registry'
        routes.append(
            (
                f'http://{router_peer_url_host(host)}:{port}',
                proxy,
                proxy_token,
                encoders.get(prefill.group_id, set()),
            )
        )

    async with aiohttp.ClientSession(
        timeout=timeout, connector=create_worker_tcp_connector(force_close=True)
    ) as client:

        async def reconcile_prefill(url, proxy, proxy_token, wanted) -> bool:
            try:
                synced = await asyncio.wait_for(
                    reconcile_encoder_registry(
                        client, url, wanted, proxy=proxy, proxy_token=proxy_token
                    ),
                    timeout=8,
                )
            except (aiohttp.ClientError, ValueError, asyncio.TimeoutError) as exc:
                logger.warning(
                    "Failed to reconcile SGLang Encoder registry on Prefill %s: %s: %s",
                    url,
                    type(exc).__name__,
                    exc,
                )
                return False
            return bool(wanted) and synced

        ready = await asyncio.gather(*(reconcile_prefill(*route) for route in routes))
    if not all(ready):
        return 'waiting for SGLang Encoder registration'
    return None
