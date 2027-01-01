"""What an engine is started with when its deployment lets it sleep."""

import json
import logging
from types import SimpleNamespace

import pytest

from gpustack.schemas.config import ModelInstanceProxyModeEnum
from gpustack.schemas.models import (
    AutoscalingPolicy,
    AutoscalingSleep,
    BackendEnum,
    ComputedResourceClaim,
    DistributedServers,
    ModelInstanceSubordinateWorker,
)
from gpustack.utils.engine_sleep import launched_for_sleep
from gpustack.worker.backends import base, sglang, vllm
from gpustack.worker.backends.sglang import SGLangServer
from gpustack.worker.backends.vllm import VLLMServer
from tests.utils.model import new_model, new_model_instance

SLEEPS = AutoscalingPolicy(sleep=AutoscalingSleep(enabled=True))


BACKENDS = {"vLLM": VLLMServer, "SGLang": SGLangServer}


def _server(
    monkeypatch,
    tmp_path,
    *,
    backend="vLLM",
    policy=SLEEPS,
    devices=("cuda",),
    fits=True,
):
    monkeypatch.setattr(sglang, "has_host_memory_for", lambda size: fits)
    server = object.__new__(BACKENDS[backend])
    server._model = new_model(
        1, "m", huggingface_repo_id="org/m", backend=backend, autoscaling_policy=policy
    )
    server._model_instance = new_model_instance(5, "m-5", 1, worker_id=1)
    server._model_instance.model_name = "m"
    server._model_path = "m"
    if backend == "SGLang":
        server._model.backend_version = "0.5.12.post1"
    server._worker = SimpleNamespace(
        ip="192.0.2.1", proxy_mode=ModelInstanceProxyModeEnum.WORKER
    )
    server._config = SimpleNamespace(data_dir=str(tmp_path), cache_dir=None)
    server._get_selected_gpu_devices = lambda: [
        SimpleNamespace(type=kind, index=i) for i, kind in enumerate(devices)
    ]
    server._pd_injection = lambda: None
    return server


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("policy", [None, AutoscalingPolicy(enabled=True)])
def test_an_engine_that_does_not_sleep_is_started_as_before(
    monkeypatch, tmp_path, policy, backend
):
    server = _server(monkeypatch, tmp_path, policy=policy, backend=backend)
    env = {"PYTHONPATH": "/opt"}
    assert server._get_sleep_arguments(env) == []
    assert env == {"PYTHONPATH": "/opt"}
    assert server._get_configured_files() == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_sleep_uses_native_options_and_no_mounted_files(monkeypatch, tmp_path, backend):
    server = _server(monkeypatch, tmp_path, backend=backend)
    env = {"PYTHONPATH": "/opt"}
    if backend == "vLLM":
        assert server._get_sleep_arguments(env) == ["--enable-sleep-mode"]
        assert env == {"PYTHONPATH": "/opt", "VLLM_SERVER_DEV_MODE": "1"}
    else:
        assert server._get_sleep_arguments(env) == [
            "--enable-memory-saver",
            "--enable-weights-cpu-backup",
        ]
        assert env == {"PYTHONPATH": "/opt"}
    assert server._get_configured_files() == []


@pytest.mark.parametrize("parameters", [["--host"], ["--host="]])
def test_vllm_sleep_requires_a_value_for_an_explicit_host(
    monkeypatch, tmp_path, parameters
):
    server = _server(monkeypatch, tmp_path)
    env = {"VLLM_SERVER_DEV_MODE": "1"}

    assert server._sleep_loopback(parameters) is None
    assert server._get_sleep_arguments(env, parameters) == []
    assert env == {"VLLM_SERVER_DEV_MODE": "0"}


def _report(server, arguments, env):
    """What the Server has of the replica once the Worker reported its launch."""

    def update(id, **fields):
        for field, value in fields.items():
            setattr(server._model_instance, field, value)

    server._update_model_instance = update
    server._record_injected_parameters(arguments, env)
    return server._model_instance


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_reported_launch_tells_that_the_engine_can_sleep(
    monkeypatch, tmp_path, backend
):
    serving = ["--host", "0.0.0.0", "--port", "8000"]
    server = _server(monkeypatch, tmp_path, backend=backend)
    env = {"HF_TOKEN": "hf_example", "NAME": "gpustack"}
    arguments = serving + server._get_sleep_arguments(env)
    assert launched_for_sleep(_report(server, arguments, env))

    server = _server(monkeypatch, tmp_path, backend=backend, policy=None)
    arguments = serving + server._get_sleep_arguments({})
    assert not launched_for_sleep(_report(server, arguments, {}))


@pytest.mark.parametrize(
    "access_key",
    [
        # As the Server generates them.
        "3192253c1f4a9b7e",
        # The former token of a Worker, and names that anybody may choose.
        "3192253c-c11c-75ed-6334-ea9505da4ad9",
        "sleep",
    ],
)
@pytest.mark.parametrize(
    "secret", ["c11c75ed6334ea9505da4ad9c11c75ed", "control", "my_own-secret"]
)
def test_the_reported_launch_hides_gpustack_keys(
    monkeypatch, tmp_path, access_key, secret
):
    server = _server(monkeypatch, tmp_path)
    key = f"gpustack_{access_key}_{secret}"
    env = {}
    arguments = server._get_sleep_arguments(env) + ["--served-by", key, f"--a={key}"]

    instance = _report(server, arguments, env)

    reported = instance.injected_backend_parameters
    assert "--served-by=[redacted]" in reported and "--a=[redacted]" in reported
    assert key not in str(reported)
    assert launched_for_sleep(instance)


def _sleep(level):
    return AutoscalingPolicy(sleep=AutoscalingSleep(enabled=True, level=level))


@pytest.mark.parametrize(
    "level, fits, model, loras, keeps_weights",
    [
        ("auto", True, {}, [], True),
        ("L1", True, {}, [], True),
        ("auto", False, {}, [], False),
        ("L1", False, {}, [], False),
        ("L2", True, {}, [], False),
        # These would not come back from disk, or nobody would notice.
        ("L2", True, {}, ["adapter"], True),
        ("L2", True, {"backend_parameters": ["--quantization=awq"]}, [], True),
        ("L2", True, {"backend_parameters": ["--load-format", "gguf"]}, [], True),
        ("L2", True, {"categories": ["speech_to_text"]}, [], True),
        ("auto", False, {}, ["adapter"], True),
    ],
)
def test_sglang_is_told_at_its_start_where_the_weights_go(
    monkeypatch, tmp_path, level, fits, model, loras, keeps_weights
):
    server = _server(
        monkeypatch, tmp_path, backend="SGLang", policy=_sleep(level), fits=fits
    )
    for field, value in model.items():
        setattr(server._model, field, value)
    server._model_instance.mounted_loras = loras

    arguments = server._get_sleep_arguments({})

    assert arguments == ["--enable-memory-saver"] + (
        ["--enable-weights-cpu-backup"] if keeps_weights else []
    )


@pytest.mark.parametrize("fits", [False, True])
def test_sglang_does_not_launch_for_l2_if_reload_would_change_its_name(
    monkeypatch, tmp_path, fits
):
    server = _server(
        monkeypatch, tmp_path, backend="SGLang", policy=_sleep("L2"), fits=fits
    )
    server._model_path = "/weights/m"
    assert server._get_sleep_arguments({}) == [
        "--enable-memory-saver",
        "--enable-weights-cpu-backup",
    ]


@pytest.mark.parametrize(
    "version, parameters, env, enabled",
    [
        ("1.0.0", [], {}, False),
        ("1.0.1", ["--api-key inference"], {}, False),
        ("1.0.1", ["--admin-api-key control"], {}, True),
        ("1.0.1", ["--api-key inference"], {"SGLANG_ADMIN_API_KEY": "control"}, True),
        ("0.5.12.post1", [], {}, True),
    ],
)
def test_sglang_sleep_requires_the_configured_admin_key_on_new_serving_versions(
    monkeypatch, tmp_path, version, parameters, env, enabled
):
    server = _server(monkeypatch, tmp_path, backend="SGLang")
    server._model.backend_version = version
    server._model.backend_parameters = parameters
    original = env.copy()

    assert ("--enable-memory-saver" in server._get_sleep_arguments(env)) == enabled
    assert server._native_sleep_enabled == enabled
    assert env == original


@pytest.mark.parametrize("mirrored", [False, True])
def test_sglang_sleep_uses_a_worker_key_only_if_it_reaches_the_engine(
    monkeypatch, tmp_path, mirrored
):
    monkeypatch.setattr(
        base.runtime_envs, "GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT", mirrored
    )
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "worker-key")
    server = _server(monkeypatch, tmp_path, backend="SGLang")
    server._model.backend_version = "1.0.1"

    env = server._get_configured_env(is_distributed=False)

    assert ("SGLANG_ADMIN_API_KEY" in env) is (not mirrored)
    assert ("--enable-memory-saver" in server._get_sleep_arguments(env)) is (
        not mirrored
    )


def test_sglang_does_not_sleep_on_several_gpus(monkeypatch, tmp_path):
    server = _server(monkeypatch, tmp_path, backend="SGLang", devices=("cuda",) * 2)
    server._model_instance.gpu_indexes = [0, 1]
    env = {}
    assert server._get_sleep_arguments(env) == []
    assert env == {}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "change",
    [
        {"devices": ("rocm",)},
        {"devices": ()},
        {"model": {"backend_parameters": ["--data-parallel-size=2"]}},
        {"model": {"backend_version": "0.4.5"}},
        {"subordinate": True},
    ],
)
def test_an_engine_that_cannot_sleep_is_started_as_before(
    monkeypatch, tmp_path, change, backend
):
    server = _server(
        monkeypatch,
        tmp_path,
        backend=backend,
        devices=change.get("devices", ("cuda",)),
    )
    for field, value in change.get("model", {}).items():
        setattr(server._model, field, value)
    if change.get("subordinate"):
        server._model_instance.distributed_servers = DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
        )
    env = {}
    assert server._get_sleep_arguments(env) == []
    assert env == {}
    assert server._get_configured_files() == []


def _pooled(monkeypatch, tmp_path, *, marked=True, **kwargs):
    """A deployment of a resource pool: it has no autoscaling of its own."""
    server = _server(monkeypatch, tmp_path, policy=None, **kwargs)
    server._model.backend_version = "0.34.0"
    server._model_instance.gpu_indexes = [0]
    server._model_instance.computed_resource_claim = ComputedResourceClaim(
        vram={0: 1}, gpu_uuids={0: "GPU-a"}, pool_sleep=True if marked else None
    )
    return server


@pytest.mark.parametrize(
    "parameters, vram, uuids, passed",
    [
        ([], 900, {0: "GPU-a"}, True),
        (["--max-model-len=1024"], 900, {0: "GPU-a"}, True),
        (["--gpu-memory-utilization=0.5"], 500, {0: "GPU-a"}, False),
        (["--gpu_memory_utilization", "0.9"], 900, {0: "GPU-a"}, False),
        (["--config=/etc/vllm.yaml"], 900, {0: "GPU-a"}, False),
        # Claimed by the size of the model, or what the deployment says.
        ([], 300, {0: "GPU-a"}, False),
        # Outside of a pool, nothing changes.
        ([], 900, None, False),
    ],
)
def test_an_engine_of_a_pool_takes_the_share_it_claims(
    monkeypatch, tmp_path, parameters, vram, uuids, passed
):
    server = _server(monkeypatch, tmp_path, policy=None)
    server._model.backend_parameters = parameters
    server._model_instance.computed_resource_claim = ComputedResourceClaim(
        vram={0: vram}, gpu_uuids=uuids
    )
    device = SimpleNamespace(index=0, memory=SimpleNamespace(total=1000))
    status = SimpleNamespace(gpu_devices=[device])
    server._worker = SimpleNamespace(id=1, ip="10.0.0.1", status=status)
    server._model_path = "/models/m"
    server._backend_family = BackendEnum.VLLM
    server.inference_backend = None
    server.build_versioned_command_args = lambda defaults: (list(defaults), True)
    server._get_observability_arguments = lambda arguments, env: []
    server._get_injected_backend_parameters = lambda *arguments: []
    server._build_extended_kv_cache_arguments = lambda ctx: []
    server._build_ascend_310p_arguments = lambda ctx: []

    command, _ = server._build_command_args(
        8000, False, entrypoint=["vllm", "serve"], env={}
    )

    assert ("--gpu-memory-utilization=0.9" in command) is passed


def test_an_engine_of_a_pool_that_sleeps_gets_its_control(monkeypatch, tmp_path):
    server = _pooled(monkeypatch, tmp_path)
    assert "--enable-sleep-mode" in server._get_sleep_arguments({})
    unmarked = _pooled(monkeypatch, tmp_path, marked=False)
    assert unmarked._get_sleep_arguments({}) == []


@pytest.mark.parametrize("kind", ["cann", "rocm"])
def test_an_engine_of_a_pool_may_sleep_on_other_gpus(monkeypatch, tmp_path, kind):
    server = _pooled(monkeypatch, tmp_path, devices=(kind,))
    assert "--enable-sleep-mode" in server._get_sleep_arguments({})


@pytest.mark.parametrize("fits", [True, False])
def test_sglang_keeps_its_weights_for_a_pool(monkeypatch, tmp_path, fits):
    """The deployment has no sleep settings of its own, and others wait."""
    server = _pooled(monkeypatch, tmp_path, backend="SGLang", fits=fits)
    server._model.backend_version = "0.5.12"
    assert server._get_sleep_arguments({}) == [
        "--enable-memory-saver",
        "--enable-weights-cpu-backup",
    ]


@pytest.mark.parametrize(
    "change",
    [
        {
            "backend": "SGLang",
            "model": {"backend_version": "0.5.12"},
            "devices": ("cann",),
        },
        {"devices": ()},
        {"model": {"backend_version": "0.9.2"}},
        {"model": {"backend": "llama-box"}},
        {"model": {"backend_parameters": ["--tensor-parallel-size=2"]}},
        {"model": {"backend_parameters": ["-tp", "2"]}},
        {"model": {"backend_parameters": ["--pipeline-parallel-size=2"]}},
        {"model": {"categories": ["speech_to_text"]}},
        {"devices": ("cuda", "cuda"), "gpu_indexes": [0, 1]},
        {"subordinate": True},
    ],
    ids=str,
)
def test_an_engine_of_a_pool_that_cannot_sleep_is_to_stop(
    monkeypatch, tmp_path, change
):
    """Started without sleep, it cannot be put to sleep and is stopped."""
    server = _pooled(
        monkeypatch,
        tmp_path,
        **{k: v for k, v in change.items() if k in ("backend", "devices", "token")},
    )
    for field, value in change.get("model", {}).items():
        object.__setattr__(server._model, field, value)
    server._model_instance.gpu_indexes = change.get("gpu_indexes", [0])
    if change.get("subordinate"):
        server._model_instance.distributed_servers = DistributedServers(
            subordinate_workers=[ModelInstanceSubordinateWorker(worker_id=2)]
        )
    env = {}
    assert server._get_sleep_arguments(env) == []
    assert env == {}


def _command(server, env):
    """The command of an engine, and what of it is reported as GPUStack's."""
    server._worker = SimpleNamespace(
        id=1, ip="10.0.0.1", status=None, proxy_mode=ModelInstanceProxyModeEnum.WORKER
    )
    server._model_path = "/models/m"
    server._backend_family = BackendEnum.VLLM
    server.inference_backend = None
    server.build_versioned_command_args = lambda defaults: (list(defaults), True)
    server._get_observability_arguments = lambda arguments, env: []
    server._get_fast_load_arguments = lambda env: []
    server._build_extended_kv_cache_arguments = lambda ctx: []
    server._build_ascend_310p_arguments = lambda ctx: []
    return server._build_command_args(
        8000, False, entrypoint=["vllm", "serve"], env=env
    )


SEGMENTS = "PYTORCH_NPU_ALLOC_CONF"


@pytest.mark.parametrize("defaults_first", [True, False])
@pytest.mark.parametrize(
    "given, expected",
    [
        (None, "expandable_segments:False"),
        ("expandable_segments:True", "expandable_segments:False"),
        (
            "max_split_size_mb:512,expandable_segments:True",
            "max_split_size_mb:512,expandable_segments:False",
        ),
        ("max_split_size_mb:512", "max_split_size_mb:512,expandable_segments:False"),
    ],
)
def test_an_engine_that_sleeps_on_ascend_has_no_expandable_segments(
    monkeypatch, tmp_path, caplog, defaults_first, given, expected
):
    monkeypatch.setattr(base, "is_ascend_310p", lambda devices: False)
    monkeypatch.setattr(base, "is_ascend_a5", lambda devices: False)
    server = _pooled(monkeypatch, tmp_path, devices=("cann",))
    server._model.env = {SEGMENTS: given} if given else None
    env = dict(server._model.env or {})
    caplog.set_level(logging.INFO, logger=vllm.__name__)

    if defaults_first:
        server._set_ascend_env(env)
    server._get_sleep_arguments(env)
    if not defaults_first:
        server._set_ascend_env(env)

    assert env[SEGMENTS] == expected
    told = [r for r in caplog.records if "expandable segments" in r.getMessage()]
    assert len(told) == ("True" in (given or ""))


@pytest.mark.parametrize(
    "version, variable, option",
    [
        ("0.10.2", False, False),
        ("0.11.0", True, False),
        ("0.18.0", True, False),
        ("0.23.0", True, True),
        ("0.34.0", False, True),
        # Not known, so whatever it may read.
        (None, True, True),
        ("nightly-custom", True, True),
    ],
)
def test_the_weight_format_is_set_the_way_the_version_reads_it(
    monkeypatch, tmp_path, version, variable, option
):
    server = _pooled(monkeypatch, tmp_path, devices=("cann",))
    server._model.backend_version = version
    env = {}
    command, injected = _command(server, env)
    assert (env.get("VLLM_ASCEND_ENABLE_NZ") == "0") is variable
    assert ("--additional-config" in command) is option
    assert ("--additional-config" in injected) is option


@pytest.mark.parametrize(
    "parameters",
    [
        ["--additional-config", '{"enable_cpu_binding": true}'],
        ['--additional_config={"enable_cpu_binding": true}'],
    ],
)
def test_the_weight_format_joins_the_users_additional_config(
    monkeypatch, tmp_path, parameters
):
    server = _pooled(monkeypatch, tmp_path, devices=("cann",))
    server._model.backend_parameters = [
        "--max-num-seqs=64",
        *parameters,
        "--max-model-len=4096",
    ]
    command, injected = _command(server, {})
    (index,) = [
        i
        for i, token in enumerate(command)
        if token.replace("_", "-").startswith("--additional-config")
    ]
    assert json.loads(command[index + 1]) == {
        "enable_cpu_binding": True,
        "weight_nz_mode": 0,
    }
    for own in ("--max-num-seqs=64", "--max-model-len=4096"):
        assert own in command
        assert own not in injected
    assert "--additional-config" in injected and "--enable-sleep-mode" in injected


def test_the_launch_on_ascend_is_reported_without_secrets(monkeypatch, tmp_path):
    server = _pooled(monkeypatch, tmp_path, devices=("cann",))
    key = "gpustack_3192253c1f4a9b7e_c11c75ed6334ea9505da4ad9c11c75ed"
    server._model.backend_parameters = [f'--additional-config={{"name": "{key}"}}']
    env = {}
    command, injected = _command(server, env)
    assert key in str(command)

    instance = _report(server, injected, env)

    assert launched_for_sleep(instance)
    reported = str(instance.injected_backend_parameters)
    assert "weight_nz_mode" in reported and key not in reported


@pytest.mark.parametrize(
    "devices, marked, parameters",
    [
        (("cuda",), True, []),
        (("cann",), False, []),
        # It could not wake, so it is started as the user wants it.
        (("cann",), True, ["--additional-config.weight_nz_mode=1"]),
    ],
)
def test_other_engines_keep_their_segments_and_weight_format(
    monkeypatch, tmp_path, devices, marked, parameters
):
    server = _pooled(monkeypatch, tmp_path, devices=devices, marked=marked)
    server._model.backend_parameters = parameters
    env = {SEGMENTS: "expandable_segments:True"}
    command, _ = _command(server, env)
    assert env[SEGMENTS] == "expandable_segments:True"
    assert "VLLM_ASCEND_ENABLE_NZ" not in env
    assert [t for t in command if t.startswith("--additional-config")] == parameters
    assert ("--enable-sleep-mode" in command) is (devices == ("cuda",))
