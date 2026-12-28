"""The evaluation cache key follows the Worker facts a verdict depends on."""

from gpustack.scheduler.evaluator import make_hashable_key
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.workers import KernelInfo
from tests.fixtures.workers.fixtures import linux_cpu_1


def _key(**kernel):
    worker = linux_cpu_1()
    worker.status.kernel = KernelInfo(name="Linux", **kernel)
    return make_hashable_key(ModelSpec(source="local_path", local_path="/m"), [worker])


def test_kernel_architecture_changes_the_key():
    # Image platforms are matched on the kernel's name and architecture.
    assert _key(architecture="x86_64") != _key(architecture="aarch64")


def test_kernel_release_does_not_change_the_key():
    assert _key(release="6.1.0", version="#1") == _key(release="6.8.0", version="#2")
