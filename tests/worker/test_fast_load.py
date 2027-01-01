"""When a vLLM replica reads its weights with fastsafetensors."""

from types import SimpleNamespace

import pytest
from gpustack_runtime.detector import ManufacturerEnum

from gpustack.worker import fast_load
from gpustack.worker.log_sources import instance_log_dir

GIB = 1024**3


@pytest.fixture
def weights(tmp_path):
    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(b"x" * 1024)
    return directory


def test_local_safetensors_on_cuda_can_be_read_with_it(weights):
    assert fast_load.unsupported_reason(["cuda"], [], {}, str(weights)) is None


@pytest.mark.parametrize(
    "gpu_types",
    [[], ["rocm"], ["cuda", "rocm"], [None]],
)
def test_only_nvidia_cuda_gpus_read_with_it(weights, gpu_types):
    assert fast_load.unsupported_reason(gpu_types, [], {}, str(weights))


@pytest.mark.parametrize(
    "parameters",
    [
        ["--load-format=auto"],
        ["--load-format", "safetensors"],
        ["--load_format=fastsafetensors"],
        ["--max-model-len 4096 --load-format runai_streamer"],
        ["--config", "/etc/vllm.yaml"],
        ["--model-loader-extra-config={}"],
        ["--quantization=bitsandbytes"],
        ["--quantization", "bitsandbytes"],
        ["--speculative-config={\"model\": \"draft\"}"],
    ],
)
def test_a_deployment_that_chooses_how_weights_are_read_is_left_alone(
    weights, parameters
):
    assert fast_load.unsupported_reason(["cuda"], parameters, {}, str(weights))


@pytest.mark.parametrize(
    "env",
    [
        {"VLLM_LOAD-FORMAT": "auto"},
        {"LOAD_FORMAT": "auto"},
    ],
)
def test_a_load_format_chosen_in_the_environment_is_left_alone(weights, env):
    assert fast_load.unsupported_reason(["cuda"], [], env, str(weights))


def test_load_format_in_an_unrelated_environment_value_does_not_disable_fast_load(
    weights,
):
    assert (
        fast_load.unsupported_reason(
            ["cuda"], [], {"MODEL_DESCRIPTION": "uses load_format auto"}, str(weights)
        )
        is None
    )


def test_quantized_safetensors_can_be_read_with_it(weights):
    assert (
        fast_load.unsupported_reason(["cuda"], ["--quantization=fp8"], {}, str(weights))
        is None
    )


@pytest.mark.parametrize(
    "files",
    [
        [],
        ["pytorch_model.bin"],
        ["model.gguf"],
        ["model.safetensors", "model-q4.gguf"],
        ["nested/model.safetensors"],
    ],
)
def test_only_local_safetensors_files_are_read_with_it(tmp_path, files):
    directory = tmp_path / "model"
    directory.mkdir()
    for name in files:
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_bytes(b"x")

    assert fast_load.unsupported_reason(["cuda"], [], {}, str(directory))


@pytest.mark.parametrize("path", [None, "", "/does/not/exist"])
def test_weights_that_are_not_here_are_not_read_with_it(path):
    assert fast_load.unsupported_reason(["cuda"], [], {}, path)


def test_a_single_weights_file_is_not_read_with_it(weights):
    assert fast_load.unsupported_reason(
        ["cuda"], [], {}, str(weights / "model.safetensors")
    )


# 10 GiB in five files. Twice the weights is the larger need.
SHARDS = [2 * GIB] * 5
# 10 GiB in one file: read while the same 10 GiB wait to be filled.
ONE_FILE = [10 * GIB]


@pytest.mark.parametrize(
    "files, claim, free, fits",
    [
        # The engine's whole claim, which leaves no room for a second copy
        # on top of it.
        (SHARDS, 44 * GIB, 47 * GIB, True),
        (SHARDS, 44 * GIB, 44 * GIB, False),
        (SHARDS, 44 * GIB, 44 * GIB + 1, True),
        (SHARDS, 12 * GIB, 20 * GIB, False),
        (SHARDS, 12 * GIB, 20 * GIB + 1, True),
        (ONE_FILE, 12 * GIB, 20 * GIB + 1, False),
        (ONE_FILE, 12 * GIB, 23 * GIB, False),
        (ONE_FILE, 12 * GIB, 23 * GIB + 1, True),
        # One file holds most of the weights.
        ([8 * GIB, 2 * GIB], 12 * GIB, 21 * GIB, False),
        ([8 * GIB, 2 * GIB], 12 * GIB, 21 * GIB + 1, True),
    ],
)
def test_a_gpu_needs_room_for_the_claim_and_for_loading(files, claim, free, fits):
    reason = fast_load.room_shortage({0: claim}, [0], files, {0: free})

    assert (reason is None) == fits


@pytest.mark.parametrize(
    "claims, gpus, free, fits",
    [
        ({0: 12 * GIB, 1: 12 * GIB}, [0, 1], {0: 21 * GIB, 1: 21 * GIB}, True),
        # One GPU has no room for loading, or none for its claim.
        ({0: 12 * GIB, 1: 12 * GIB}, [0, 1], {0: 21 * GIB, 1: 20 * GIB}, False),
        ({0: 12 * GIB, 1: 22 * GIB}, [0, 1], {0: 21 * GIB, 1: 21 * GIB}, False),
        # GPUs of other replicas do not matter.
        ({0: 12 * GIB}, [0], {0: 21 * GIB, 1: GIB}, True),
        # What cannot be known stops it.
        ({0: 12 * GIB}, [0, 1], {0: 21 * GIB, 1: 21 * GIB}, False),
        ({0: 12 * GIB, 1: 12 * GIB}, [0, 1], {0: 21 * GIB}, False),
        ({0: 12 * GIB}, [0], None, False),
        ({0: 12 * GIB}, [], {0: 21 * GIB}, False),
    ],
)
def test_every_gpu_of_the_replica_needs_the_room(claims, gpus, free, fits):
    reason = fast_load.room_shortage(claims, gpus, SHARDS, free)

    assert (reason is None) == fits


@pytest.mark.parametrize("files", [[], [0]])
def test_unknown_weights_size_stops_it(files):
    assert fast_load.room_shortage({0: GIB}, [0], files, {0: 40 * GIB})


def test_the_reason_names_what_is_missing():
    claim = fast_load.room_shortage({1: 4 * GIB}, [1], [GIB], {1: 3 * GIB})
    loading = fast_load.room_shortage({1: GIB}, [1], SHARDS, {1: 12 * GIB})

    assert claim == "GPU 1 has 3072 MiB free, not more than the 4096 MiB claimed"
    assert loading == (
        "GPU 1 has 12288 MiB free, not more than the 20480 MiB needed while "
        "10240 MiB of weights are loaded"
    )


def _gpu(**fields):
    return SimpleNamespace(uuid="gpu", manufacturer=ManufacturerEnum.NVIDIA, **fields)


def test_free_memory_is_read_from_every_gpu(monkeypatch):
    devices = [
        _gpu(index=0, memory=49140, memory_used=140),
        _gpu(index=1, memory=24564, memory_used=24000),
    ]
    monkeypatch.setattr(
        "gpustack.detectors.runtime.runtime.detect_devices", lambda fast=True: devices
    )

    assert fast_load.free_gpu_memory() == {0: 49000 * 1024**2, 1: 564 * 1024**2}


@pytest.mark.parametrize(
    "devices",
    [
        [_gpu(index=0, memory=0, memory_used=0)],
        [_gpu(index=0, memory=49140, memory_used=None)],
    ],
)
def test_free_memory_that_cannot_be_read_is_unknown(monkeypatch, devices):
    monkeypatch.setattr(
        "gpustack.detectors.runtime.runtime.detect_devices", lambda fast=True: devices
    )

    assert fast_load.free_gpu_memory() is None


def test_free_memory_is_unknown_when_detection_fails(monkeypatch):
    def fail(fast=True):
        raise RuntimeError("no NVML")

    monkeypatch.setattr("gpustack.detectors.runtime.runtime.detect_devices", fail)

    assert fast_load.free_gpu_memory() is None


@pytest.mark.parametrize(
    "injected",
    [
        ["--load-format=fastsafetensors"],
        ["--host", "h", "--load-format", "fastsafetensors"],
    ],
)
def test_a_failed_start_with_it_is_remembered_for_the_replica(tmp_path, injected):
    assert not fast_load.failed_before(str(tmp_path), 7)

    assert fast_load.remember_failure(str(tmp_path), "qwen-7", 7, injected)

    assert fast_load.failed_before(str(tmp_path), 7)
    assert not fast_load.failed_before(str(tmp_path), 8)
    marker = instance_log_dir(tmp_path, "qwen-7", 7) / "fastsafetensors-failed"
    assert "fastsafetensors" in marker.read_text()


@pytest.mark.parametrize("injected", [None, [], ["--load-format=auto"]])
def test_a_failed_start_without_it_is_not_remembered(tmp_path, injected):
    assert not fast_load.remember_failure(str(tmp_path), "qwen-7", 7, injected)

    assert not fast_load.failed_before(str(tmp_path), 7)


def test_the_mark_joins_the_logs_the_replica_already_has(tmp_path):
    existing = instance_log_dir(tmp_path, "renamed", 7)
    existing.mkdir()

    fast_load.remember_failure(
        str(tmp_path), "qwen-7", 7, ["--load-format=fastsafetensors"]
    )

    assert (existing / "fastsafetensors-failed").exists()
    assert fast_load.failed_before(str(tmp_path), 7)
