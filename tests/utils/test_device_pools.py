import pytest

from gpustack.utils.device_pools import (
    finds_no_device,
    refuses_foreign_gpu,
    refuses_own_gpu,
)

REJECTED = "Pod was rejected: Allocate failed due to "
OPERATOR = REJECTED + (
    "rpc error: code = FailedPrecondition desc = pod ns/a may take only accelerators "
)


@pytest.mark.parametrize(
    "message, own, foreign, none_left",
    [
        (
            OPERATOR + '[GPU-1] of resource pool "p", cannot allocate',
            True,
            False,
            False,
        ),
        (
            OPERATOR + 'outside every resource pool: it belongs to resource pool "p"',
            False,
            True,
            False,
        ),
        (OPERATOR + "[GPU-1] outside every resource pool", False, False, False),
        (
            REJECTED + "no healthy devices present; cannot allocate unhealthy devices "
            "nvidia.com/gpu.shared, which is unexpected",
            False,
            False,
            True,
        ),
        (
            REJECTED + "requested number of devices unavailable for amd.com/gpu. "
            "Requested: 1, Available: 0, which is unexpected",
            False,
            False,
            True,
        ),
        (REJECTED + "the plugin did not answer", False, False, False),
        ("OOMKilled", False, False, False),
        ("", False, False, False),
    ],
)
def test_who_refused_a_pod_and_why(message, own, foreign, none_left):
    assert refuses_own_gpu(message) is own
    assert refuses_foreign_gpu(message) is foreign
    assert finds_no_device(message) is none_left
