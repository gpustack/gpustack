from types import SimpleNamespace

import pytest

from gpustack.worker.backends import vllm


def _backend(device_types):
    backend = vllm.VLLMServer.__new__(vllm.VLLMServer)
    backend._config = SimpleNamespace(ray_port_range="41000-41999")
    backend._worker = SimpleNamespace(ip="10.0.0.2")
    backend._model_instance = SimpleNamespace(worker_ip="10.0.0.1")
    backend._selected_gpu_devices_cache = [
        SimpleNamespace(index=index, type=kind)
        for index, kind in enumerate(device_types)
    ]
    return backend


@pytest.mark.parametrize("leader", [True, False])
def test_a_ray_node_offers_the_gpus_of_its_replica_whatever_else_it_detects(leader):
    """Ray registers one accelerator type per node and may settle on another
    device, such as an NPU it takes for a TPU; the GPUs the placement group
    waits for are then missing unless the node states them."""
    _, args, _ = _backend(["cuda", "cuda"])._build_ray_configuration(is_leader=leader)
    assert "--num-gpus=2" in args


def test_a_ray_node_of_other_devices_leaves_their_count_to_ray():
    _, args, _ = _backend(["cann"])._build_ray_configuration(is_leader=False)
    assert not any(arg.startswith("--num-gpus") for arg in args)
