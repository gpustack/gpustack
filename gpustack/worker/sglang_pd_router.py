"""Assemble and probe static peers for the native SGLang Router."""

from contextlib import nullcontext
import ipaddress
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import httpx

if TYPE_CHECKING:
    from gpustack.worker.pd_router import PeerAddress, PeerMap


class SGLangPeerNotReady(RuntimeError):
    """The Router cannot classify and admit this complete P/D group yet."""


def router_peer_url_host(host: str) -> str:
    """Wrap IPv6 literal addresses in brackets for URL formatting."""
    stripped = host.strip("[]")
    try:
        if ipaddress.ip_address(stripped).version == 6:
            return f"[{stripped}]"
    except ValueError:
        pass
    return host


def _static_peers(peers: "PeerMap") -> Dict[str, Tuple[str, "PeerAddress"]]:
    endpoints: Dict[str, Tuple[str, "PeerAddress"]] = {}
    for role in ("prefill", "decode"):
        members = peers.get(role) or []
        if not members:
            raise SGLangPeerNotReady(f"No ready SGLang {role} endpoint")
        for member in members:
            url = f"http://{router_peer_url_host(member.ip)}:{member.port}"
            identity = (role, member)
            if url in endpoints and endpoints[url] != identity:
                raise SGLangPeerNotReady(f"Conflicting SGLang {role} endpoint {url}")
            endpoints[url] = identity
    return endpoints


def render_sglang_worker_urls(peers: "PeerMap") -> List[str]:
    """Pass one variadic flag containing the complete static P/D group."""
    return ["--worker-urls", *_static_peers(peers)]


def validate_sglang_peer_readiness(
    peers: "PeerMap",
    client: Optional[httpx.Client] = None,
) -> None:
    """Verify the same HTTP metadata the native Router reads at startup."""
    with (
        nullcontext(client)
        if client is not None
        else httpx.Client(timeout=2, trust_env=False)
    ) as http:
        for url, (role, peer) in _static_peers(peers).items():
            try:
                http.get(f"{url}/health").raise_for_status()
                response = http.get(f"{url}/server_info")
                response.raise_for_status()
                info = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise SGLangPeerNotReady(
                    f"SGLang {role} at {url} is not ready"
                ) from exc
            if not isinstance(info, dict) or info.get("disaggregation_mode") != role:
                raise SGLangPeerNotReady(
                    f"SGLang {role} at {url} has the wrong PD role"
                )
            if role == "prefill":
                bootstrap = info.get("disaggregation_bootstrap_port")
                expected_bootstrap = peer.ports.get("bootstrap")
                if (
                    type(bootstrap) is not int
                    or not 0 < bootstrap <= 65535
                    or expected_bootstrap is None
                    or bootstrap != expected_bootstrap
                ):
                    raise SGLangPeerNotReady(
                        f"SGLang prefill at {url} has an invalid bootstrap port"
                    )
