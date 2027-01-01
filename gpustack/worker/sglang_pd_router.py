"""Assemble and probe static peers for the native SGLang Router."""

from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import httpx

from gpustack.utils.model_tokenizer import TOKENIZER_TEMPLATE
from gpustack.utils.pd_router_command import router_peer_url_host

if TYPE_CHECKING:
    from gpustack.worker.pd_router import PeerAddress, PeerMap


class SGLangPeerNotReady(RuntimeError):
    """The Router cannot classify and admit this complete P/D group yet."""


def _static_peers(peers: "PeerMap") -> Dict[str, Tuple[str, "PeerAddress"]]:
    endpoints = {}
    for role in ('prefill', 'decode'):
        members = peers.get(role) or []
        if not members:
            raise SGLangPeerNotReady(f'No ready SGLang {role} endpoint')
        for member in members:
            url = f'http://{router_peer_url_host(member.ip)}:{member.port}'
            identity = (role, member)
            if url in endpoints and endpoints[url] != identity:
                raise SGLangPeerNotReady(f'Conflicting SGLang {role} endpoint {url}')
            endpoints[url] = identity
    return endpoints


def render_sglang_worker_urls(peers: "PeerMap") -> List[str]:
    """Pass one variadic flag containing the complete static P/D group."""
    return ['--worker-urls', *_static_peers(peers)]


def validate_sglang_peer_readiness(
    peers: "PeerMap",
    client: Optional[httpx.Client] = None,
    *,
    require_kv_events: bool = False,
) -> None:
    """Verify the same HTTP metadata the native Router reads at startup."""
    with (
        nullcontext(client)
        if client is not None
        else httpx.Client(timeout=2, trust_env=False)
    ) as http:
        for url, (role, peer) in _static_peers(peers).items():
            try:
                http.get(f'{url}/health').raise_for_status()
                response = http.get(f'{url}/server_info')
                response.raise_for_status()
                info = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise SGLangPeerNotReady(
                    f'SGLang {role} at {url} is not ready'
                ) from exc
            if not isinstance(info, dict) or info.get('disaggregation_mode') != role:
                raise SGLangPeerNotReady(
                    f'SGLang {role} at {url} has the wrong PD role'
                )
            if role == 'prefill':
                bootstrap = info.get('disaggregation_bootstrap_port')
                expected_bootstrap = peer.ports.get('bootstrap')
                if (
                    type(bootstrap) is not int
                    or not 0 < bootstrap <= 65535
                    or expected_bootstrap is None
                    or bootstrap != expected_bootstrap
                ):
                    raise SGLangPeerNotReady(
                        f'SGLang prefill at {url} has an invalid bootstrap port'
                    )
                if require_kv_events and not _is_expected_publisher(info, peer):
                    raise SGLangPeerNotReady(
                        f'SGLang prefill at {url} has no matching KV Events publisher'
                    )


def sglang_publisher_error(
    info: dict,
    *,
    hosts: Tuple[str, ...],
    port: int,
    ranks: int,
    load_port: Optional[int] = None,
) -> Optional[str]:
    """Check the Engine's discovery contract without echoing its response."""
    events = info.get('kv_events')
    if not isinstance(events, dict):
        return 'missing kv_events publisher'
    if events.get('endpoint_host') not in hosts:
        return 'kv_events.endpoint_host does not match the publisher'
    block_size = events.get('block_size')
    if type(block_size) is not int or block_size <= 0:
        return 'kv_events.block_size must be a positive integer'
    expected = {
        'publisher': 'zmq',
        'endpoint_port_base': port,
        'dp_size': ranks,
        'topic': '',
    }
    if load_port is not None:
        expected.update(load_endpoint_port_base=load_port, load_topic='load')
    for field, value in expected.items():
        actual = events.get(field)
        if type(actual) is not type(value) or actual != value:
            return f'kv_events.{field} must be {value!r}'
    return None


def _is_expected_publisher(info: dict, peer: "PeerAddress") -> bool:
    expected_port = peer.ports.get('kv_events')
    # The Router subscribes using the publisher count but dispatches using
    # the top-level replica and attention sizes. Both must cover the same ranks.
    dp = 1 if info.get('dp_size') is None else info['dp_size']
    attention = 1 if info.get('attn_dp_size') is None else info['attn_dp_size']
    return (
        expected_port is not None
        and all(type(n) is int and n > 0 for n in (dp, attention))
        and peer.kv_events_count == dp * attention
        and 0 < expected_port <= 65536 - peer.kv_events_count
        and sglang_publisher_error(
            info,
            hosts=('*', '0.0.0.0', '::', '[::]', peer.ip),
            port=expected_port,
            ranks=peer.kv_events_count,
        )
        is None
        and info['kv_events']['block_size'] == 128
    )


def bind_sglang_tokenizer(args: List[str], model_path: Optional[str]) -> List[str]:
    """Point native tokenizer mode at the installed deployment tokenizer."""
    if not model_path:
        raise SGLangPeerNotReady(
            'SGLang Router requires a resolved deployment tokenizer'
        )
    tokenizer = Path(model_path) / 'tokenizer.json'
    if (
        not tokenizer.is_file()
        or not tokenizer.with_name('tokenizer_config.json').is_file()
    ):
        raise SGLangPeerNotReady('SGLang Router requires local tokenizer assets')
    if args.count('--tokenizer-path') != 1:
        raise SGLangPeerNotReady('SGLang Router requires one managed tokenizer path')
    index = args.index('--tokenizer-path') + 1
    if index == len(args) or args[index] not in (TOKENIZER_TEMPLATE, str(tokenizer)):
        raise SGLangPeerNotReady('SGLang Router requires the deployment tokenizer path')
    return [*args[:index], str(tokenizer), *args[index + 1 :]]
