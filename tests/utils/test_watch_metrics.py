"""The watch-rotation counter is registered once and exposed with labels."""

import pytest
from prometheus_client import CollectorRegistry

from gpustack.utils.watch_metrics import (
    WATCH_ROTATIONS_METRIC,
    record_watch_rotation,
    register_watch_rotation_metrics,
    reset_watch_rotation_counts,
    watch_rotation_counts,
)


@pytest.fixture(autouse=True)
def _clean_counts():
    reset_watch_rotation_counts()
    yield
    reset_watch_rotation_counts()


def test_registration_is_idempotent_per_registry():
    reset_watch_rotation_counts()
    record_watch_rotation("models", "swapped")
    record_watch_rotation("models", "aborted")
    registry = CollectorRegistry()

    register_watch_rotation_metrics(registry)
    register_watch_rotation_metrics(registry)

    assert (
        registry.get_sample_value(
            WATCH_ROTATIONS_METRIC,
            {"resource": "models", "result": "swapped"},
        )
        == 1
    )
    assert (
        registry.get_sample_value(
            WATCH_ROTATIONS_METRIC,
            {"resource": "models", "result": "aborted"},
        )
        == 1
    )


def test_counter_rejects_unknown_results():
    with pytest.raises(ValueError, match="unknown watch rotation result"):
        record_watch_rotation("models", "maybe")
    assert watch_rotation_counts() == {}
