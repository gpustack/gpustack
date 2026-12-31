"""The direct path's usage report names the key it authenticated with."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from gpustack.api import middlewares
from gpustack.schemas.model_usage import OperationEnum


@pytest.fixture
def captured_metrics(monkeypatch):
    captured = []

    async def _capture(metrics):
        captured.extend(metrics)

    monkeypatch.setattr(middlewares, "accumulate_gateway_metrics", _capture)
    return captured


def _request(api_key):
    state = {
        "user": SimpleNamespace(id=5),
        "model": SimpleNamespace(id=9, name="qwen3-0.6b", cluster_id=1),
        "start_time": datetime.now(timezone.utc),
    }
    if api_key is not None:
        state["api_key"] = api_key
    return SimpleNamespace(state=SimpleNamespace(**state), headers={})


@pytest.mark.asyncio
@pytest.mark.parametrize("with_key", [True, False])
async def test_report_carries_the_key_id_beside_the_access_key(
    captured_metrics, with_key
):
    """The row id is stamped at request time beside the access key, so the
    flush can tell a key from a tombstone or a replacement under the same
    value. Cookie traffic carries neither."""
    api_key = SimpleNamespace(id=58, access_key="ak") if with_key else None

    await middlewares.record_model_usage(
        _request(api_key), None, OperationEnum.CHAT_COMPLETION
    )

    (metric,) = captured_metrics
    assert metric.api_key_id == (58 if with_key else None)
    assert metric.access_key == ("ak" if with_key else None)
