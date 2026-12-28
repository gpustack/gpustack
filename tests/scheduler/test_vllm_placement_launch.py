"""Check vLLM placement and Worker arguments against the same deployment."""

from unittest.mock import AsyncMock

import pytest

from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.models import BackendEnum
from gpustack.utils.command import find_last_parameter
from tests.fixtures.workers.fixtures import linux_nvidia_19_4090_24gx2
from tests.scheduler.test_vllm_version_placement import _find_candidate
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
        update={"env": {"TP": "1"}, "image_name": "vendor/vllm:stable"}
    )
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[backend])
    )

    candidate, messages = await _find_candidate(
        config, monkeypatch, model, worker, {model.backend: BackendEnum.VLLM}
    )
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == tp * pp

    instance = server._model_instance
    instance.distributed_servers = None
    instance.worker_id = worker.id
    instance.gpu_indexes = candidate.gpu_indexes
    server._get_selected_gpu_devices.return_value = [
        gpu for gpu in worker.status.gpu_devices if gpu.index in candidate.gpu_indexes
    ]
    argv, _ = server._build_command_args(
        instance.port,
        is_distributed=False,
        entrypoint=server._get_configured_entrypoint(),
    )
    assert find_last_parameter(
        argv, ["tensor-parallel-size", "tp"], tokenized=True
    ) == str(tp)
    pipeline = find_last_parameter(
        argv, ["pipeline-parallel-size", "pp"], tokenized=True
    )
    assert (pipeline or "1") == str(pp)
