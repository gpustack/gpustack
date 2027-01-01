"""Which vLLM replicas are started to read their weights with fastsafetensors."""

from types import SimpleNamespace

import pytest

from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.models import (
    AutoscalingPolicy,
    AutoscalingSleep,
    ComputedResourceClaim,
    DistributedServers,
    ModelInstanceSubordinateWorker,
    SpeculativeConfig,
)
from gpustack.utils.command import find_bool_parameter, find_last_parameter
from gpustack.worker import fast_load
from gpustack.worker.backends.vllm import VLLMServer
from tests.utils.model import new_model, new_model_instance

GIB = 1024**3
SHARD = 2 * GIB
WEIGHTS = 4 * SHARD
CLAIM = 10 * GIB
IMAGE_WITH_IT = {"vllm": "0.34.0", "fastsafetensors": "0.5.0"}


@pytest.fixture
def weights(tmp_path):
    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    for i in range(4):
        with open(directory / f"model-{i}.safetensors", "wb") as f:
            f.truncate(SHARD)
    return directory


def _server(
    monkeypatch,
    tmp_path,
    weights,
    *,
    free=2 * WEIGHTS + GIB,
    claim=CLAIM,
    dependencies=IMAGE_WITH_IT,
    parameters=None,
    env=None,
    devices=("cuda",),
    policy=None,
):
    monkeypatch.setattr(fast_load, "free_gpu_memory", lambda: {0: free, 1: free})
    server = object.__new__(VLLMServer)
    server._model = new_model(
        1,
        "m",
        huggingface_repo_id="org/m",
        backend="vLLM",
        backend_parameters=parameters or [],
        env=env,
        autoscaling_policy=policy,
    )
    instance = new_model_instance(
        5,
        "m-5",
        1,
        worker_id=1,
        gpu_indexes=list(range(len(devices))),
        computed_resource_claim=ComputedResourceClaim(
            vram={i: claim for i in range(len(devices))}
        ),
    )
    instance.resolved_path = str(weights)
    server._model_instance = instance
    server._worker = SimpleNamespace(
        id=1, ip="10.0.0.1", proxy_mode=ModelInstanceProxyModeEnum.WORKER
    )
    server._config = SimpleNamespace(
        data_dir=str(tmp_path), log_dir=str(tmp_path / "log")
    )
    server._resolved_image_dependencies = dependencies
    server._get_selected_gpu_devices = lambda: [
        SimpleNamespace(type=kind, index=i, vendor="NVIDIA", arch_family=None)
        for i, kind in enumerate(devices)
    ]
    return server


def test_a_replica_with_room_reads_its_weights_with_it(monkeypatch, tmp_path, weights):
    server = _server(monkeypatch, tmp_path, weights)
    env = {}

    assert server._get_fast_load_arguments(env) == ["--load-format=fastsafetensors"]
    assert env == {"VLLM_FASTSAFETENSORS_QUEUE_SIZE": "-1"}


def test_an_engine_that_claims_most_of_the_gpu_reads_its_weights_with_it(
    monkeypatch, tmp_path, weights
):
    server = _server(monkeypatch, tmp_path, weights, claim=43 * GIB, free=47 * GIB)

    assert server._get_fast_load_arguments({})


def test_weights_in_a_single_file_need_more_room(monkeypatch, tmp_path):
    directory = tmp_path / "single"
    directory.mkdir()
    with open(directory / "model.safetensors", "wb") as f:
        f.truncate(WEIGHTS)

    server = _server(monkeypatch, tmp_path, directory, free=2 * WEIGHTS + GIB)
    assert server._get_fast_load_arguments({}) == []

    server = _server(monkeypatch, tmp_path, directory, free=2 * WEIGHTS + 4 * GIB)
    assert server._get_fast_load_arguments({})


def test_weights_that_cannot_be_read_are_left_to_the_engine(
    monkeypatch, tmp_path, weights
):
    listed = [weights / "model-0.safetensors", weights / "gone.safetensors"]
    monkeypatch.setattr(fast_load, "safetensors_files", lambda path: listed)
    server = _server(monkeypatch, tmp_path, weights)

    assert server._get_fast_load_arguments({}) == []


def test_the_users_queue_size_is_kept(monkeypatch, tmp_path, weights):
    server = _server(monkeypatch, tmp_path, weights)
    env = {"VLLM_FASTSAFETENSORS_QUEUE_SIZE": "2"}

    assert server._get_fast_load_arguments(env)
    assert env == {"VLLM_FASTSAFETENSORS_QUEUE_SIZE": "2"}


@pytest.mark.parametrize(
    "changes",
    [
        # Custom images, older runner images and unknown versions.
        {"dependencies": None},
        {"dependencies": {}},
        {"dependencies": {"vllm": "0.34.0"}},
        {"devices": ("rocm",)},
        {"parameters": ["--load-format=auto"]},
        {"parameters": ["--load-format", "safetensors"]},
        {"env": {"VLLM_LOAD_FORMAT": "auto"}},
        # No more free memory than twice the weights, or than the claim.
        {"free": 2 * WEIGHTS},
        {"free": 2 * WEIGHTS + GIB, "claim": 2 * WEIGHTS + GIB},
    ],
)
def test_other_replicas_read_their_weights_the_default_way(
    monkeypatch, tmp_path, weights, changes
):
    server = _server(monkeypatch, tmp_path, weights, **changes)
    env = {}

    assert server._get_fast_load_arguments(env) == []
    assert env == {}


def test_every_gpu_needs_the_room(monkeypatch, tmp_path, weights):
    server = _server(monkeypatch, tmp_path, weights, devices=("cuda", "cuda"))
    assert server._get_fast_load_arguments({})

    monkeypatch.setattr(
        fast_load, "free_gpu_memory", lambda: {0: 3 * WEIGHTS, 1: 2 * WEIGHTS}
    )
    assert server._get_fast_load_arguments({}) == []


def test_unreadable_gpu_memory_keeps_the_default_way(monkeypatch, tmp_path, weights):
    server = _server(monkeypatch, tmp_path, weights)
    monkeypatch.setattr(fast_load, "free_gpu_memory", lambda: None)

    assert server._get_fast_load_arguments({}) == []


def test_a_draft_model_keeps_the_default_way(monkeypatch, tmp_path, weights):
    server = _server(monkeypatch, tmp_path, weights)
    server._model.speculative_config = SpeculativeConfig(
        enabled=True, algorithm="eagle3", draft_model="org/draft"
    )

    assert server._get_fast_load_arguments({}) == []


def test_a_replica_spread_over_workers_keeps_the_default_way(
    monkeypatch, tmp_path, weights
):
    server = _server(monkeypatch, tmp_path, weights)
    server._model_instance.distributed_servers = DistributedServers(
        subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
    )

    assert server._get_fast_load_arguments({}) == []


def test_a_replica_that_failed_with_it_keeps_the_default_way(
    monkeypatch, tmp_path, weights
):
    server = _server(monkeypatch, tmp_path, weights)
    fast_load.remember_failure(
        str(tmp_path / "log" / "serve"),
        "m-5",
        5,
        ["--load-format=fastsafetensors"],
    )

    assert server._get_fast_load_arguments({}) == []


def _arguments(server, env):
    server.inference_backend = None
    server._model_path = str(server._model_instance.resolved_path)
    server._model_instance.ports = [4000]
    server._derive_max_model_len = lambda: 4096
    server._get_speculative_arguments = lambda: []
    server._pd_injection = lambda: None
    server._get_observability_arguments = lambda user, env: []
    return server._build_command_args(
        port=4000, is_distributed=False, entrypoint=["vllm", "serve"], env=env
    )


def test_the_argument_is_reported_as_added_by_gpustack(monkeypatch, tmp_path, weights):
    server = _server(
        monkeypatch, tmp_path, weights, parameters=["--max-model-len=4096"]
    )

    arguments, injected = _arguments(server, {})

    assert "--load-format=fastsafetensors" in injected
    assert arguments.index("--load-format=fastsafetensors") < arguments.index(
        "--max-model-len=4096"
    )


@pytest.mark.parametrize(
    "parameters",
    [["--load-format=auto"], ["--load-format auto"], ["--load_format", "dummy"]],
)
def test_the_users_load_format_is_the_only_one(
    monkeypatch, tmp_path, weights, parameters
):
    server = _server(monkeypatch, tmp_path, weights, parameters=parameters)

    arguments, injected = _arguments(server, {})

    assert not any("fastsafetensors" in a for a in arguments)
    assert not any("load" in a for a in injected)


def test_a_replica_that_may_sleep_keeps_the_default_way(monkeypatch, tmp_path, weights):
    server = _server(
        monkeypatch,
        tmp_path,
        weights,
        policy=AutoscalingPolicy(sleep=AutoscalingSleep(enabled=True)),
    )
    env = {}

    arguments, _ = _arguments(server, env)

    assert "--enable-sleep-mode" in arguments
    assert not any("fastsafetensors" in a for a in arguments)
    assert "VLLM_FASTSAFETENSORS_QUEUE_SIZE" not in env


def test_a_custom_command_is_left_alone(monkeypatch, tmp_path, weights):
    server = _server(monkeypatch, tmp_path, weights)
    server._model.run_command = "vllm serve /models/m"

    arguments, _ = _arguments(server, {})

    assert not any("fastsafetensors" in a for a in arguments)


@pytest.mark.parametrize(
    "mode, worker_ip, options, role, expected",
    [
        (ModelInstanceProxyModeEnum.WORKER, "10.0.0.1", [], None, "127.0.0.1"),
        (ModelInstanceProxyModeEnum.TUNNEL, "2001:db8::1", [], None, "::1"),
        (
            ModelInstanceProxyModeEnum.WORKER,
            "10.0.0.1",
            ["--host=127.0.0.2"],
            None,
            "127.0.0.2",
        ),
        (ModelInstanceProxyModeEnum.WORKER, "10.0.0.1", ["--host 0.0.0.0"], None, None),
        (ModelInstanceProxyModeEnum.DIRECT, "10.0.0.1", [], None, None),
        (ModelInstanceProxyModeEnum.TUNNEL, "10.0.0.1", [], "decode", None),
    ],
)
def test_native_sleep_only_opens_development_mode_on_a_local_engine(
    monkeypatch, tmp_path, weights, mode, worker_ip, options, role, expected
):
    server = _server(
        monkeypatch,
        tmp_path,
        weights,
        parameters=options,
        policy=AutoscalingPolicy(sleep=AutoscalingSleep(enabled=True)),
    )
    server._worker.ip, server._worker.proxy_mode = worker_ip, mode
    server._model_instance.role = role
    env = {"VLLM_SERVER_DEV_MODE": "1"}

    arguments, injected = _arguments(server, env)

    assert find_bool_parameter(arguments, ["enable-sleep-mode"], tokenized=True) is (
        expected is not None
    )
    if expected is None:
        assert env["VLLM_SERVER_DEV_MODE"] == "0"
    else:
        assert env["VLLM_SERVER_DEV_MODE"] == "1"
        assert find_last_parameter(arguments, ["host"], tokenized=True) == expected
        assert find_last_parameter(injected, ["host"], tokenized=True) == expected


def test_an_isolated_engine_is_not_created_without_its_launch_report(
    monkeypatch, tmp_path, weights
):
    server = _server(
        monkeypatch,
        tmp_path,
        weights,
        parameters=["--host=127.0.0.1", "--enable-sleep-mode"],
        policy=AutoscalingPolicy(sleep=AutoscalingSleep(enabled=True)),
    )
    _arguments(server, {})
    server._get_deployment_metadata = lambda: SimpleNamespace(distributed=False)
    server._get_configured_image = lambda: "vllm"
    server._get_configured_entrypoint = lambda entrypoint: entrypoint
    server._get_serving_port = lambda: 4000
    server._get_configured_env = lambda **_: {}
    server._set_epd_nixl_conv_state_layout = lambda *_: None
    server._get_serving_command_script = lambda _: None

    def failed_report(injected, env):
        assert injected.count("--enable-sleep-mode") == 1
        assert find_last_parameter(injected, ["host"], tokenized=True) == "127.0.0.1"
        assert env["VLLM_SERVER_DEV_MODE"] == "1"
        return False

    server._record_injected_parameters = failed_report
    server._create_workload = lambda **_: pytest.fail("Unreported native Sleep launch")

    with pytest.raises(RuntimeError, match="Cannot publish"):
        server._start()
