import argparse
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from gpustack.worker.backends.ascend_mindie import (
    AscendMindIEParameters,
    AscendMindIEServer,
)
import pytest


@pytest.mark.parametrize(
    "world_size, local_world_size, args, expected",
    [
        # The following cases are a forward derivation, which means that
        # the world size is not provided,
        # and is determined by input parameters.
        [
            -1,
            -1,
            ["--pipeline-parallel-size=2", "--tensor-parallel-size=8"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                pipeline_parallel_size=2,
                tensor_parallel_size=8,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        [
            -1,
            -1,
            ["--tensor-parallel-size=8"],
            AscendMindIEParameters(
                world_size=8,
                tensor_parallel_size=8,
                moe_tensor_parallel_size=8,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        [
            -1,
            -1,
            ["--data-parallel-size=2", "--tensor-parallel-size=8"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                data_parallel_size=2,
                tensor_parallel_size=8,
                moe_tensor_parallel_size=16,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        [
            -1,
            -1,
            ["--context-parallel-size=2", "--tensor-parallel-size=8"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                context_parallel_size=2,
                tensor_parallel_size=8,
                moe_tensor_parallel_size=16,
                data_parallel_size=1,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        [
            -1,
            -1,
            ["--moe-expert-parallel-size=2", "--moe-tensor-parallel-size=8"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                tensor_parallel_size=8,
                moe_expert_parallel_size=2,
                moe_tensor_parallel_size=8,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        # The following cases are a backward derivation, which means that
        # the world size is provided,
        # and provided partial parameters.
        [
            16,
            8,
            ["--pipeline-parallel-size=2"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                pipeline_parallel_size=2,
                tensor_parallel_size=8,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        [
            16,
            8,
            ["--tensor-parallel-size=8"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                tensor_parallel_size=8,
                moe_tensor_parallel_size=16,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        [
            16,
            8,
            ["--data-parallel-size=2"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                data_parallel_size=2,
                tensor_parallel_size=8,
                moe_tensor_parallel_size=16,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        [
            16,
            8,
            ["--context-parallel-size=2"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                context_parallel_size=2,
                tensor_parallel_size=8,
                moe_tensor_parallel_size=16,
                data_parallel_size=1,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
        [
            16,
            8,
            ["--moe-expert-parallel-size=2"],
            AscendMindIEParameters(
                world_size=16,
                local_world_size=8,
                moe_expert_parallel_size=2,
                tensor_parallel_size=16,
                moe_tensor_parallel_size=8,
                max_prefill_tokens=8192,
                max_input_token_len=8192,
                max_iter_times=8192,
            ),
        ],
    ],
)
@pytest.mark.asyncio
async def test_ascend_mindie_parameters_parallelism_default(
    world_size, local_world_size, args, expected: AscendMindIEParameters
):
    actual = AscendMindIEParameters(
        world_size=world_size,
        local_world_size=local_world_size,
    )
    actual.from_args_and_envs(args)
    assert actual == expected


@pytest.mark.parametrize(
    "world_size, local_world_size, args, exception_msg",
    [
        # The following cases are a forward derivation, which means that
        # the world size is not provided,
        # and is determined by input parameters.
        [
            -1,
            -1,
            ["--pipeline-parallel-size=-1"],
            "--pipeline-parallel-size must be greater than 0",
        ],
        [
            -1,
            -1,
            ["--tensor-parallel-size=3"],
            "--tensor-parallel-size must be the power of 2",
        ],
        [
            -1,
            -1,
            ["--data-parallel-size=3"],
            "--data-parallel-size must be the power of 2",
        ],
        [
            -1,
            -1,
            ["--context-parallel-size=3"],
            "--context-parallel-size must be the power of 2",
        ],
        [
            -1,
            -1,
            ["--sequence-parallel-size=3"],
            "--sequence-parallel-size must be the power of 2",
        ],
        [
            -1,
            -1,
            ["--moe-tensor-parallel-size=3"],
            "--moe-tensor-parallel-size must be the power of 2",
        ],
        [
            -1,
            -1,
            ["--moe-expert-parallel-size=3"],
            "--moe-expert-parallel-size must be the power of 2",
        ],
        [
            -1,
            -1,
            ["--pipeline-parallel-size=2", "--data-parallel-size=4"],
            "--pipeline-parallel-size 2 and --data-parallel-size 4 are incompatible, set --pipeline-parallel-size to 1 or disable data parallelism",
        ],
        [
            -1,
            -1,
            ["--data-parallel-size=4", "--context-parallel-size=2"],
            "--data-parallel-size 4 and --context-parallel-size 2 are incompatible, set --data-parallel-size to 1 or disable context parallelism",
        ],
        [
            -1,
            -1,
            ["--sequence-parallel-size=4", "--tensor-parallel-size=2"],
            "--sequence-parallel-size 4 must be equal to --tensor-parallel-size 2",
        ],
        [
            -1,
            -1,
            [
                "--data-parallel-size=4",
                "--tensor-parallel-size=2",
            ],  # DP and TP are compatible
            "",  # No exception expected
        ],
        [
            -1,
            -1,
            [
                "--context-parallel-size=2",
                "--tensor-parallel-size=4",
            ],  # CP and TP are compatible
            "",  # No exception expected
        ],
        [
            -1,
            -1,
            [
                "--sequence-parallel-size=4",
                "--tensor-parallel-size=4",
            ],  # SP and TP are compatible
            "",  # No exception expected
        ],
        # The following cases are a backward derivation, which means that
        # the world size is provided,
        # and provided partial parameters.
        # These situations should not normally occur,
        # if they do, it means we have made the wrong choice in resource selection.
        [
            4,
            4,
            ["--pipeline-parallel-size=2", "--tensor-parallel-size=4"],
            "--pipeline-parallel-size 2 and --tensor-parallel-size 4 must be multiples of world size: 4",
        ],
        [
            16,
            4,
            ["--tensor-parallel-size=8"],
            "--tensor-parallel-size 8 must be less or equal to local world size: 4 or equal to world size: 16",
        ],
        [
            32,
            8,
            ["--data-parallel-size=2", "--tensor-parallel-size=8"],
            "--data-parallel-size 2 and --tensor-parallel-size 8 must be multiples of world size: 32",
        ],
        [
            32,
            8,
            ["--context-parallel-size=2", "--tensor-parallel-size=8"],
            "--context-parallel-size 2 and --tensor-parallel-size 8 must be multiples of world size: 32",
        ],
        [
            16,
            4,
            ["--moe-expert-parallel-size=4", "--moe-tensor-parallel-size=8"],
            "--moe-tensor-parallel-size 8 must be less or equal to local world size: 4 or equal to world size: 16",
        ],
        [
            16,
            8,
            ["--moe-expert-parallel-size=4", "--moe-tensor-parallel-size=8"],
            "--moe-expert-parallel-size 4and --moe-tensor-parallel-size 8 must be multiples of world size: 16",
        ],
        [
            32,
            8,
            ["--moe-tensor-parallel-size=8"],
            "--moe-tensor-parallel-size 8 must be equal to world size: 32",
        ],
    ],
)
@pytest.mark.asyncio
async def test_ascend_mindie_parameters_parallelism_violation(
    world_size,
    local_world_size,
    args,
    exception_msg: str,
):
    """
    Test AscendMindIEParameters.from_args for various parallelism violations.
    """
    if not exception_msg:
        # No exception expected
        params = AscendMindIEParameters(
            world_size=world_size,
            local_world_size=local_world_size,
        )
        params.from_args_and_envs(args)
        return

    with pytest.raises(argparse.ArgumentTypeError, match=exception_msg):
        params = AscendMindIEParameters(
            world_size=world_size,
            local_world_size=local_world_size,
        )
        params.from_args_and_envs(args)


@pytest.mark.parametrize(
    "args, envs, expected",
    [
        [["--max-link-num", "100"], {"NPU_MEMORY_FRACTION": "0.5"}, 0.5],
        [["--npu-memory-fraction", "0.5"], {"NPU_MEMORY_FRACTION": "0.9"}, 0.5],
        [[], {"NPU_MEMORY_FRACTION": "0.5"}, 0.5],
    ],
)
def test_ascend_mindie_parameters_npu_memory_fraction(args, envs, expected):
    params = AscendMindIEParameters()
    params.from_args_and_envs(args, envs)

    assert params.npu_memory_fraction == expected


def test_ascend_mindie_parameters_changed_backend_parameters():
    baseline = AscendMindIEParameters(max_seq_len=32768)
    baseline.from_args_and_envs([])

    params = AscendMindIEParameters(max_seq_len=32768)
    params.from_args_and_envs(["--max-seq-len", "8192", "--dtype", "float16"])

    assert params.changed_backend_parameters(baseline) == [
        "--max-seq-len",
        "8192",
        "--max-input-token-len",
        "8192",
        "--max-prefill-tokens",
        "8192",
        "--max-iter-times",
        "8192",
        "--dtype",
        "float16",
    ]


def test_filter_user_defined_parameters():
    parameters = [
        "--max-seq-len",
        "8192",
        "--max-input-token-len",
        "8192",
        "--dtype",
        "float16",
    ]
    user_backend_parameters = ["--max-input-token-len", "4096", "--dtype=bfloat16"]

    assert AscendMindIEServer._filter_user_defined_parameters(
        parameters,
        user_backend_parameters,
    ) == ["--max-seq-len", "8192"]


def test_backend_parameter_name_keeps_store_true_no_prefix():
    assert AscendMindIEServer._backend_parameter_name("--no-metrics") == "no-metrics"
    assert (
        AscendMindIEServer._backend_parameter_name("--no-enable-split")
        == "enable-split"
    )


@pytest.mark.parametrize(
    'value', ["vllm's mode", 'vllm --max-seq-len=1024 --dtype=bfloat16']
)
@pytest.mark.parametrize('explicit', [False, True])
def test_mindie_launch_readers_preserve_opaque_argv(monkeypatch, value, explicit):
    from gpustack.worker.backends import ascend_mindie as module

    server = AscendMindIEServer.__new__(AscendMindIEServer)
    server._get_selected_gpu_devices = lambda: []
    monkeypatch.setattr(module, 'is_ascend_310p', lambda devices: True)
    argv = [f'--openai-support={value}']
    if explicit:
        argv += ['--max-seq-len=16384', '--dtype=bfloat16']
    params, _, _ = server._prepare_backend_parameters(
        local_world_size=1,
        world_size=1,
        derived_max_seq_len=32768,
        user_backend_parameters=argv,
        env={},
    )
    assert params.openai_support == value
    assert params.max_seq_len == (16384 if explicit else 8192)
    assert params.dtype == ('bfloat16' if explicit else 'float16')


def test_start_writes_timeouts_into_generated_config(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")

    server = AscendMindIEServer.__new__(AscendMindIEServer)
    server._model_path = str(model_dir)
    server._model_instance = SimpleNamespace(
        id=1,
        name="mindie-test",
        distributed_servers=None,
        gpu_indexes=[0],
        mounted_loras=None,
    )
    backend_parameters = [
        "--token-timeout",
        "1200",
        "--e2e-timeout",
        "1800",
        "--max-link-num",
        "100",
    ]
    server._model = SimpleNamespace(name="demo", backend_version=None, run_command=None)
    server._worker = SimpleNamespace(ip="127.0.0.1")
    server.inference_backend = None
    server._get_deployment_metadata = Mock(
        return_value=SimpleNamespace(distributed=False, distributed_follower=False)
    )
    server._get_configured_env = Mock(return_value={})
    server._get_serving_port = Mock(return_value=8080)
    server._derive_max_model_len = Mock(return_value=8192)
    server._flatten_backend_param = Mock(return_value=backend_parameters)
    server._get_selected_gpu_devices = Mock(return_value=[])
    server._get_mindie_config_json = Mock(
        return_value=deepcopy(server._get_mindie_config_json())
    )
    server._update_model_instance = Mock()
    server._create_workload = Mock()

    server._start()

    workload = server._create_workload.call_args.kwargs
    generated_config = next(
        item
        for item in workload["config_files"]
        if item.path == workload["env"]["MIES_CONFIG_JSON_PATH"]
    )
    server_config = json.loads(generated_config.content)["ServerConfig"]
    assert server_config["maxLinkNum"] == 100
    assert (server_config["tokenTimeout"], server_config["e2eTimeout"]) == (1200, 1800)


def test_mindie_worker_follows_placement_and_keeps_resource_and_rendering_checks():
    from types import SimpleNamespace
    from gpustack.validation.scheduler import EngineValidation

    server = AscendMindIEServer.__new__(AscendMindIEServer)
    server._model = SimpleNamespace(scheduler_validation="strict")
    decision = EngineValidation(mode="warn")
    server._model_instance = SimpleNamespace(
        name="test", scheduler_validation_result=decision
    )
    server._get_selected_gpu_devices = lambda: []
    args = [
        "--tensor-parallel-size=3",
        "--enable-split",
        "--split-chunk-tokens=17",
        '--rope-scaling={"factor":2}',
    ]
    params, _, _ = server._prepare_backend_parameters(3, 3, 8192, args, {})
    assert params.tensor_parallel_size == 3
    assert params.split_chunk_tokens == 17
    assert params.rope_scaling_parsed == {"factor": 2}
    for flag, message in [
        ("--npu-memory-fraction=2", "npu-memory-fraction"),
        ("--kv-pool-config=bad", "valid JSON"),
        ("--enable-lookahead", "enable-lookahead"),
    ]:
        with pytest.raises(argparse.ArgumentTypeError, match=message):
            server._prepare_backend_parameters(3, 3, 8192, [*args, flag], {})
    server._model.scheduler_validation = "warn"
    decision.mode = "strict"
    with pytest.raises(argparse.ArgumentTypeError, match="power of 2"):
        server._prepare_backend_parameters(3, 3, 8192, args[:1], {})


def test_serving_script_env_applies_the_scripts_own_settings():
    from gpustack.worker.backends.ascend_mindie import serving_script_env

    effective = serving_script_env(
        {
            "MINDIE_LOG_TO_STDOUT": "0",
            "MINDIE_LLM_LOG_LEVEL": "DEBUG",
            "ATB_LOG_LEVEL": "",
            "X": "1",
        }
    )

    # Fixed exports replace the launch's value.
    assert effective["MINDIE_LOG_TO_STDOUT"] == "1"
    # Re-exported variables keep the launch's value or take the fallback.
    assert effective["MINDIE_LLM_LOG_LEVEL"] == "DEBUG"
    assert effective["MINDIE_LOG_LEVEL"] == "INFO"
    # `${NAME:-fallback}` also replaces an empty value.
    assert effective["ATB_LOG_LEVEL"] == "ERROR"
    assert effective["X"] == "1"
    # A shell-only fallback is absent from the engine environment.
    assert "CANN_HOME" not in effective


def test_serving_script_env_applies_fallback_to_an_inherited_empty_cann_home():
    from gpustack.worker.backends.ascend_mindie import serving_script_env

    # Shell assignments retain the export status of inherited variables.
    assert serving_script_env({"CANN_HOME": ""})["CANN_HOME"] == "/usr/local/Ascend"


@pytest.mark.parametrize("script", [True, False])
def test_mindie_records_the_environment_after_its_serving_script(monkeypatch, script):
    server = AscendMindIEServer.__new__(AscendMindIEServer)
    server._model_instance = SimpleNamespace(name="mindie-test")
    server._get_configured_image = Mock(return_value="image")
    server._override_entrypoint = lambda command, args, script: (command, args)
    server._get_configured_resources = Mock(return_value={})
    server._get_configured_mounts = Mock(return_value=[])
    server._get_configured_ports = Mock(return_value=[])
    server._get_container_env_config = Mock(
        return_value=SimpleNamespace(user=0, group=0, shm_size_gib=1)
    )
    server._should_enable_rdma = Mock(return_value=False)
    server._host_ipc_enabled = Mock(return_value=False)
    server._resolve_shm_size = Mock(return_value=None)
    server._format_shm_size_for_log = Mock(return_value="")
    server._transform_workload_plan = lambda plan: plan
    server._record_injected_env = Mock()
    monkeypatch.setattr(
        "gpustack.worker.backends.ascend_mindie.create_workload", Mock()
    )
    env = {"MINDIE_LOG_TO_STDOUT": "0"}

    server._create_workload(
        deployment_metadata=SimpleNamespace(name="mindie-test", distributed=False),
        command=["mindieservice_daemon"],
        command_script="#!/usr/bin/bash" if script else None,
        command_args=[],
        env=env,
        config_files=[],
        working_dir="/",
    )

    (recorded,) = server._record_injected_env.call_args.args
    assert recorded["MINDIE_LOG_TO_STDOUT"] == ("1" if script else "0")
