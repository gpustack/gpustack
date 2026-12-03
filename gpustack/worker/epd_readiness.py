"""Validate the control ports used by a static E/P/D Router."""

import socket

from gpustack.worker.pd_router import PeerMap, RouterPeersUnavailable


def require_prefill_ec_ready(peers: PeerMap) -> None:
    """Check the bound Prefill EC listener before starting the Router."""
    prefills = peers.get("prefill") or []
    if not prefills:
        raise RouterPeersUnavailable(
            "E/P/D Router requires at least one ready Prefill."
        )
    for peer in prefills:
        port = peer.ports.get("ec_control")
        if port is None:
            raise RouterPeersUnavailable("Prefill has no bound EC control port.")
        try:
            with socket.create_connection((peer.ip, port), timeout=2):
                pass
        except OSError as exc:
            raise RouterPeersUnavailable(
                "Prefill EC control port is not ready for the Router "
                f"(peer {peer.ip}, port {port})."
            ) from exc
