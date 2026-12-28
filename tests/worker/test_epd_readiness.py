from unittest.mock import MagicMock

import pytest

from gpustack.worker.epd_readiness import require_prefill_ec_ready
from gpustack.worker.pd_router import PeerAddress, RouterPeersUnavailable


def test_epd_checks_the_bound_ec_listener(monkeypatch):
    connect = MagicMock()
    monkeypatch.setattr(
        "gpustack.worker.epd_readiness.socket.create_connection", connect
    )
    require_prefill_ec_ready(
        {"prefill": [PeerAddress("10.1.0.11", 31000, {"ec_control": 32000})]}
    )
    connect.assert_called_once_with(("10.1.0.11", 32000), timeout=2)


def test_epd_waits_for_a_missing_ec_listener(monkeypatch):
    error = ConnectionRefusedError()
    connect = MagicMock(side_effect=error)
    monkeypatch.setattr(
        "gpustack.worker.epd_readiness.socket.create_connection", connect
    )
    with pytest.raises(
        RouterPeersUnavailable,
        match=r"EC control port is not ready.*10\.1\.0\.11.*32000",
    ) as exc:
        require_prefill_ec_ready(
            {"prefill": [PeerAddress("10.1.0.11", 31000, {"ec_control": 32000})]}
        )
    assert exc.value.__cause__ is error
