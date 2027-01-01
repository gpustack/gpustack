import pytest

from gpustack.utils.device_pools import finds_no_device, refuses_own_gpu

REJECTED = "Pod was rejected: Allocate failed due to "
OPERATOR = REJECTED + (
    "rpc error: code = FailedPrecondition desc = pod ns/a may take only "
)


@pytest.mark.parametrize(
    "message, own, none_left",
    [
        (
            OPERATOR + "required accelerators [GPU-1], cannot allocate card c:GPU-2",
            True,
            False,
        ),
        (
            OPERATOR + "required accelerators []; required IDs are missing or invalid",
            True,
            False,
        ),
        (
            OPERATOR
            + 'accelerators outside every resource pool: it belongs to pool "p"',
            False,
            False,
        ),
        (
            REJECTED + "no healthy devices present; cannot allocate unhealthy devices "
            "nvidia.com/gpu.shared, which is unexpected",
            False,
            True,
        ),
        (
            REJECTED + "requested number of devices unavailable for amd.com/gpu. "
            "Requested: 1, Available: 0, which is unexpected",
            False,
            True,
        ),
        (REJECTED + "the plugin did not answer", False, False),
        ("OOMKilled", False, False),
        ("", False, False),
    ],
)
def test_who_refused_a_pod_and_why(message, own, none_left):
    assert refuses_own_gpu(message) is own
    assert finds_no_device(message) is none_left
