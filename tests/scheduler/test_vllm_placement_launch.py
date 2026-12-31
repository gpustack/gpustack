"""Check vLLM placement and Worker arguments against the same deployment."""

import json
from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import BackendEnum, GPUSelector, PortBand
from gpustack.utils.command import find_last_parameter
from tests.fixtures.workers.fixtures import (
    linux_nvidia_4_4080_16gx4,
    linux_nvidia_12_A40_48gx2,
    linux_nvidia_19_4090_24gx2,
)
from tests.scheduler.test_vllm_version_placement import _find_candidate
from tests.worker.backends.test_backend import _external_backend
from tests.worker.backends.test_multinode_topology import _vllm_server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options,env,command,parameters,tp,pp",
    [
        ("--tensor-parallel-size={{TP}}", {}, None, [], 2, 1),
        ("--tensor-parallel-size={{TP}}", {"TP": "1"}, None, [], 1, 1),
        ("--tp=2", {}, "serve {{model_path}} --tp=1", [], 1, 1),
        ("--tp=2", {}, None, ["--tensor-parallel-size 1"], 1, 1),
        ("--tp=1 --pp=2", {}, None, [], 1, 2),
        ("--tp={{gpu_count}}", {"gpu_count": "4"}, None, [], 1, 1),
    ],
    ids=[
        "version-env",
        "deployment-env",
        "deployment-command",
        "backend-parameters",
        "version-pipeline",
        "worker-gpu-count",
    ],
)
async def test_version_placement_matches_worker_arguments(
    config, monkeypatch, options, env, command, parameters, tp, pp
):
    worker = linux_nvidia_19_4090_24gx2()
    server = _vllm_server(None, worker.id, backend="vendor-vllm")
    model = server._model
    model.env = env
    model.run_command = command
    model.backend_parameters = parameters
    backend = server.inference_backend
    selected = backend.version_configs.root[model.backend_version].model_copy()
    selected.run_command = "serve {{model_path}} " + options
    selected.env = {"TP": "2"}
    model.backend_version = "requested"
    backend.version_configs.root[model.backend_version] = selected
    backend.default_version = "stable"
    backend.version_configs.root["stable"] = selected.model_copy(
        update={
            "env": {"TP": "1"},
            "image_name": "vendor/vllm:stable",
            "run_command": "serve {{model_path}} --tp=1",
        }
    )
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )

    candidate, messages = await _find_candidate(
        config, monkeypatch, model, worker, {model.backend: BackendEnum.VLLM}
    )
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == tp * pp

    argv = _launch_argv(server, worker, candidate)
    assert find_last_parameter(
        argv, ["tensor-parallel-size", "tp"], tokenized=True
    ) == str(tp)
    pipeline = find_last_parameter(
        argv, ["pipeline-parallel-size", "pp"], tokenized=True
    )
    assert (pipeline or "1") == str(pp)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_name", [BackendEnum.VLLM, "vendor-vllm"])
@pytest.mark.parametrize(
    "entry,version_command,model_command,parameters,manual,expected",
    [
        ("--tensor-parallel-size=2", "{{model_path}}", None, [], False, (2, 1, 1, 1)),
        ("--pipeline-parallel-size 2", None, None, [], True, (1, 2, 1, 1)),
        ("--data_parallel_size=2", None, None, [], True, (1, 1, 2, 1)),
        ("--prefill-context-parallel-size=2", None, None, [], False, (1, 1, 1, 2)),
        ("-tp=2", "-tp=1", "{{model_path}}", [], False, (2, 1, 1, 1)),
        ("-pp=2", "{{model_path}} --pp=1", None, [], False, (1, 1, 1, 1)),
        ("-dp=2", None, "{{model_path}} --dp=1", [], False, (1, 1, 1, 1)),
        ("-tp=2", None, None, ["-tp 1"], False, (1, 1, 1, 1)),
        ('--served-model-name "foo -tp=2"', None, None, [], False, (1, 1, 1, 1)),
    ],
)
async def test_entrypoint_placement_matches_worker(
    config,
    monkeypatch,
    backend_name,
    entry,
    version_command,
    model_command,
    parameters,
    manual,
    expected,
):
    worker = linux_nvidia_19_4090_24gx2()
    server = _vllm_server(None, worker.id, backend=backend_name)
    model = server._model
    backend = server.inference_backend
    version = backend.version_configs.root.pop(model.backend_version)
    model.backend_version = "nightly-custom"
    backend.version_configs.root[model.backend_version] = version
    version.custom_framework = "cuda"
    version.run_command = version_command
    version.entrypoint = "vllm serve " + entry
    backend.default_entrypoint = "vllm serve --tp=8"
    model.run_command = model_command
    model.backend_parameters = parameters
    if manual:
        model.gpu_selector = GPUSelector(
            gpu_ids=[
                f"{worker.name}:cuda:{g.index}" for g in worker.status.gpu_devices
            ],
            gpus_per_replica=2,
        )
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )
    before = model.model_dump()
    candidate, messages = await _find_candidate(
        config, monkeypatch, model, worker, {model.backend: BackendEnum.VLLM}
    )
    assert model.model_dump() == before
    assert candidate is not None, messages
    tp, pp, dp, pcp = expected
    assert len(candidate.gpu_indexes) == tp * pp * dp * pcp

    argv = _launch_argv(server, worker, candidate)
    for dimension, aliases in zip(
        expected,
        [
            ["tensor-parallel-size", "tp"],
            ["pipeline-parallel-size", "pp"],
            ["data-parallel-size", "data_parallel_size", "dp"],
            ["prefill-context-parallel-size", "pcp"],
        ],
    ):
        value = find_last_parameter(argv, aliases, tokenized=True)
        assert int(value or 1) == dimension, argv
    if manual:
        assert "--tensor-parallel-size" not in argv


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["external", "hybrid", "multi_port_external"])
async def test_managed_lb_uses_backend_override_for_placement_and_launch(
    config, monkeypatch, mode
):
    worker = linux_nvidia_19_4090_24gx2()
    server = _vllm_server(None, worker.id)
    model = server._model
    backend = server.inference_backend
    version = backend.version_configs.root[model.backend_version]
    version.custom_framework = "cuda"
    version.run_command = "serve {{model_path}} --tensor-parallel-size=2"
    model.backend_parameters = [
        f'--data-parallel-{mode.replace("_", "-")}-lb',
        "--dp=2",
        "-tp 1",
    ]
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )
    candidate, messages = await _find_candidate(config, monkeypatch, model, worker)
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 2
    argv = _launch_argv(server, worker, candidate)
    assert "--tensor-parallel-size=2" in argv

    launcher, plan = _external_backend()
    launcher._model = model
    launcher._get_selected_gpu_devices = server._get_selected_gpu_devices
    instance = launcher._model_instance
    instance.gpu_indexes = candidate.gpu_indexes
    instance.named_ports["_vllm_external_api"] = PortBand(
        base=40000, count=1 if mode == "hybrid" else 2
    )
    instance.named_ports["_vllm_multi_port_external_supervisor"] = PortBand(base=40030)
    launcher._override_entrypoint = lambda command, args, script: (command, args)
    configure = getattr(launcher, f"_configure_{mode}_workload")
    configure(plan, argv[:1], argv[1:])
    container = plan.containers[0]
    if mode == "external":
        tasks = next(f for f in container.files if f.path.endswith("tasks.json"))
        commands = [t["argv"] for t in json.loads(tasks.content)["tasks"]]
        assert len(commands) == 2
    else:
        execution = container.execution
        commands = [(execution.command or []) + (execution.args or [])]
    for command in commands:
        assert (
            find_last_parameter(command, "tensor-parallel-size", tokenized=True) == "1"
        )
        assert find_last_parameter(command, "data-parallel-size", tokenized=True) == "2"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tp,pcp,dpl,cards,pinned,expected",
    [
        (2, None, None, 2, False, None),
        (2, 2, None, 2, False, None),
        (2, None, 2, 2, False, None),
        (2, None, None, 4, False, 4),
        (1, None, None, 2, False, 2),
        (2, None, None, 2, True, 2),
    ],
)
async def test_manual_dp_gpu_count_diagnostic_and_controls(
    config, monkeypatch, tp, pcp, dpl, cards, pinned, expected
):
    worker = linux_nvidia_12_A40_48gx2() if cards == 2 else linux_nvidia_4_4080_16gx4()
    server = _vllm_server(None, worker.id)
    model = server._model
    model.env = {"GPUSTACK_MANUAL_DP": "1"}
    model.backend_parameters = [
        "--data-parallel-external-lb",
        "--data-parallel-size",
        "2",
    ]
    if pcp is not None:
        model.backend_parameters.extend(["--prefill-context-parallel-size", str(pcp)])
    if dpl is not None:
        model.backend_parameters.extend(["--data-parallel-size-local", str(dpl)])
    if pinned:
        model.gpu_selector = GPUSelector(
            gpu_ids=[
                f"{worker.name}:cuda:{gpu.index}" for gpu in worker.status.gpu_devices
            ],
            gpus_per_replica=2,
        )
    backend = server.inference_backend
    version = backend.version_configs.root[model.backend_version]
    version.custom_framework = "cuda"
    version.run_command = f"serve {{{{model_path}}}} --tensor-parallel-size={tp}"
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )

    candidate, messages = await _find_candidate(config, monkeypatch, model, worker)
    diagnostic = "\n".join(messages)
    if expected is not None:
        assert candidate is not None, messages
        assert len(candidate.gpu_indexes) == expected
        assert "GPUs per replica" not in diagnostic
    else:
        assert candidate is None
        required = tp * 2 * (pcp or 1)
        rank_width = tp * (pcp or 1)
        parallelism_parts = [f"TP={tp}", "DP=2"]
        if pcp is not None:
            parallelism_parts.append(f"PCP={pcp}")
        parallelism_desc = ", ".join(parallelism_parts)
        (shortfall,) = [
            message for message in messages if f"requires {required} GPUs" in message
        ]
        assert f"requires {required} GPUs per replica ({parallelism_desc})" in shortfall
        assert "provide only 2 eligible GPUs" in shortfall
        assert "\n- With GPUSTACK_MANUAL_DP=1, manually select" in shortfall
        assert "each deployment runs one DP rank" not in shortfall
        assert f"TP × PP × PCP = {rank_width} GPUs per DP rank" in shortfall
        assert shortfall.endswith("\n")
        assert "GiB of VRAM" in diagnostic
        assert "--gpu-memory-utilization" in diagnostic


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["internal", "external", "hybrid", "multi-port-external"]
)
async def test_vllm_dp_modes_report_missing_gpu_count(config, monkeypatch, mode):
    worker = linux_nvidia_19_4090_24gx2()
    server = _vllm_server(None, worker.id)
    model = server._model
    model.backend_parameters = ["--tp=2", "--dp=2"]
    if mode != "internal":
        model.backend_parameters.append(f"--data-parallel-{mode}-lb")
    backend = server.inference_backend
    backend.version_configs.root[model.backend_version].custom_framework = "cuda"
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )

    candidate, messages = await _find_candidate(config, monkeypatch, model, worker)
    diagnostic = "\n".join(messages)
    assert candidate is None
    assert "requires 4 GPUs per replica (TP=2, DP=2)" in diagnostic
    assert "provide only 2 eligible GPUs" in diagnostic
    assert "GPUSTACK_MANUAL_DP" not in diagnostic
    assert "--gpu-memory-utilization" in diagnostic


def _launch_argv(server, worker, candidate):
    instance = server._model_instance
    instance.distributed_servers = None
    instance.worker_id = worker.id
    instance.gpu_indexes = candidate.gpu_indexes
    server._get_selected_gpu_devices.return_value = [
        gpu for gpu in worker.status.gpu_devices if gpu.index in candidate.gpu_indexes
    ]
    entrypoint = server._get_configured_entrypoint()
    args, _ = server._build_command_args(
        instance.port, is_distributed=False, entrypoint=entrypoint
    )
    return entrypoint + args
