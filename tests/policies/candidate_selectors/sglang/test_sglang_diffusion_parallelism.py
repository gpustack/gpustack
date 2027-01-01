"""Diffusion placement honors declared SGLang launch width across sources."""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import scheduler
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import BackendEnum, CategoryEnum, GPUSelector, Model
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.utils.command import (
    has_sglang_diffusion_parallelism,
    sglang_diffusion_width,
)
from tests.fixtures.workers.fixtures import (
    linux_nvidia_1_4090_24gx1,
    linux_nvidia_4_4080_16gx4,
    linux_nvidia_5_a100_80gx2,
)

VERSION = "0.5.22-custom"
GIB = 1 << 30


def _stub_catalog(
    monkeypatch,
    *,
    entrypoint: str | None = None,
    version_run_command: str | None = None,
):
    version_cfg = {"image_name": "example/sglang"}
    if entrypoint is not None:
        version_cfg["entrypoint"] = entrypoint
    if version_run_command is not None:
        version_cfg["run_command"] = version_run_command
    definition = InferenceBackend(
        backend_name=BackendEnum.SGLANG,
        is_built_in=True,
        default_version=VERSION,
        version_configs=VersionConfigDict(root={VERSION: version_cfg}),
    )
    monkeypatch.setattr(
        InferenceBackend, "cached_all", AsyncMock(return_value=[definition])
    )
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.sglang_resource_fit_selector."
        "estimate_diffusion_model_vram",
        AsyncMock(return_value=2 * GIB),
    )
    monkeypatch.setattr(
        "gpustack.scheduler.port_budget.CacheServiceInstance.all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)


async def _find(config, monkeypatch, worker, model):
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(return_value=([worker], [])),
    )
    snapshots = {
        worker.id: WorkerPortAvailability(
            worker_id=worker.id, generation=uuid4(), port_range="40000-40063"
        )
    }
    monkeypatch.setattr(
        "gpustack.scheduler.port_budget.worker_port_snapshots",
        AsyncMock(return_value=snapshots),
    )
    session = AsyncMock()
    session.in_transaction = lambda: False
    return await scheduler.find_candidate(
        session,
        config,
        model,
        [worker],
        [],
        resource_view=ResourceView([]),
        backend_families={},
        families_by_owner={},
    )


def _diffusion_model(
    category: CategoryEnum,
    *,
    run_command: str | None = None,
    backend_parameters: list[str] | None = None,
    gpu_selector: GPUSelector | None = None,
) -> Model:
    return Model(
        name="diffusion-model",
        source="huggingface",
        huggingface_repo_id="test/diffusion",
        categories=[category],
        backend=BackendEnum.SGLANG,
        backend_version=VERSION,
        run_command=run_command,
        backend_parameters=backend_parameters,
        gpu_selector=gpu_selector,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("category", [CategoryEnum.IMAGE, CategoryEnum.VIDEO])
@pytest.mark.parametrize(
    "source",
    ["entrypoint", "version_run_command", "model_run_command", "backend_parameters"],
)
@pytest.mark.parametrize("flag", ["--num-gpus=2", "--tp-size=2"])
async def test_diffusion_auto_selection_reads_width_from_each_source(
    config, monkeypatch, category, source, flag
):
    entrypoint = f"sglang serve {flag}" if source == "entrypoint" else None
    version_cmd = (
        f"--model-path {{{{model_path}}}} {flag}"
        if source == "version_run_command"
        else None
    )
    model_cmd = (
        f"--model-path {{{{model_path}}}} {flag}"
        if source == "model_run_command"
        else None
    )
    params = [flag] if source == "backend_parameters" else None
    _stub_catalog(monkeypatch, entrypoint=entrypoint, version_run_command=version_cmd)

    model = _diffusion_model(category, run_command=model_cmd, backend_parameters=params)
    candidate, messages = await _find(
        config, monkeypatch, linux_nvidia_5_a100_80gx2(), model
    )
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 2

    single_gpu_candidate, single_gpu_messages = await _find(
        config, monkeypatch, linux_nvidia_1_4090_24gx1(), model
    )
    assert single_gpu_candidate is None
    assert "requires 2 GPUs" in " ".join(single_gpu_messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("category", [CategoryEnum.IMAGE, CategoryEnum.VIDEO])
@pytest.mark.parametrize(
    "source",
    ["entrypoint", "version_run_command", "model_run_command", "backend_parameters"],
)
@pytest.mark.parametrize("flag", ["--num-gpus=2", "--tp-size=2"])
async def test_diffusion_manual_selection_honors_width_from_each_source(
    config, monkeypatch, category, source, flag
):
    entrypoint = f"sglang serve {flag}" if source == "entrypoint" else None
    version_cmd = (
        f"--model-path {{{{model_path}}}} {flag}"
        if source == "version_run_command"
        else None
    )
    model_cmd = (
        f"--model-path {{{{model_path}}}} {flag}"
        if source == "model_run_command"
        else None
    )
    params = [flag] if source == "backend_parameters" else None
    _stub_catalog(monkeypatch, entrypoint=entrypoint, version_run_command=version_cmd)

    two_gpu_worker = linux_nvidia_5_a100_80gx2()
    two_gpu_model = _diffusion_model(
        category,
        run_command=model_cmd,
        backend_parameters=params,
        gpu_selector=GPUSelector(
            gpu_ids=[f"{two_gpu_worker.name}:cuda:0", f"{two_gpu_worker.name}:cuda:1"]
        ),
    )
    candidate, messages = await _find(
        config, monkeypatch, two_gpu_worker, two_gpu_model
    )
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 2

    four_gpu_worker = linux_nvidia_4_4080_16gx4()
    four_gpu_model = _diffusion_model(
        category,
        run_command=model_cmd,
        backend_parameters=params,
        gpu_selector=GPUSelector(
            gpu_ids=[f"{four_gpu_worker.name}:cuda:{i}" for i in range(4)]
        ),
    )
    four_candidate, four_messages = await _find(
        config, monkeypatch, four_gpu_worker, four_gpu_model
    )
    assert four_candidate is not None, four_messages
    assert len(four_candidate.gpu_indexes) == 2

    one_gpu_worker = linux_nvidia_1_4090_24gx1()
    one_gpu_model = _diffusion_model(
        category,
        run_command=model_cmd,
        backend_parameters=params,
        gpu_selector=GPUSelector(gpu_ids=[f"{one_gpu_worker.name}:cuda:0"]),
    )
    session = AsyncMock()
    session.in_transaction = lambda: False
    await scheduler.set_sglang_manual_width(session, one_gpu_model, {})
    assert one_gpu_model.gpu_selector.gpus_per_replica is None
    one_candidate, one_messages = await _find(
        config, monkeypatch, one_gpu_worker, one_gpu_model
    )
    assert one_candidate is None
    assert "world size (2)" in " ".join(one_messages)


@pytest.mark.asyncio
async def test_diffusion_source_and_flag_precedence(config, monkeypatch):
    _stub_catalog(monkeypatch, entrypoint="sglang serve --num-gpus=4")
    worker = linux_nvidia_4_4080_16gx4()

    # run_command overrides entrypoint for the same flag.
    model = _diffusion_model(CategoryEnum.VIDEO, run_command="--num-gpus=2")
    candidate, messages = await _find(config, monkeypatch, worker, model)
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 2

    # backend_parameters override run_command for the same flag.
    model = _diffusion_model(
        CategoryEnum.IMAGE,
        run_command="--num-gpus=4",
        backend_parameters=["--num-gpus=2"],
    )
    candidate, messages = await _find(config, monkeypatch, worker, model)
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 2

    # --num-gpus takes precedence over --tp-size regardless of source order.
    _stub_catalog(monkeypatch, entrypoint="sglang serve --num-gpus=2")
    model = _diffusion_model(
        CategoryEnum.IMAGE,
        backend_parameters=["--tp-size=1"],
    )
    candidate, messages = await _find(config, monkeypatch, worker, model)
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 2

    _stub_catalog(monkeypatch)
    model = _diffusion_model(
        CategoryEnum.VIDEO,
        run_command="--num-gpus=4 --tp-size=2",
    )
    candidate, messages = await _find(config, monkeypatch, worker, model)
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 4


@pytest.mark.asyncio
async def test_diffusion_ignores_short_tp_alias(config, monkeypatch):
    _stub_catalog(monkeypatch)
    worker = linux_nvidia_5_a100_80gx2()
    model = _diffusion_model(CategoryEnum.IMAGE, run_command="--tp=2")
    candidate, messages = await _find(config, monkeypatch, worker, model)
    assert candidate is not None, messages
    assert len(candidate.gpu_indexes) == 1


@pytest.mark.asyncio
async def test_diffusion_auto_refusal_handles_missing_worker_status(
    config, monkeypatch
):
    _stub_catalog(monkeypatch)
    worker = linux_nvidia_1_4090_24gx1()
    model = _diffusion_model(CategoryEnum.IMAGE, backend_parameters=["--num-gpus=2"])
    from gpustack.policies.candidate_selectors.sglang_resource_fit_selector import (
        SGLangResourceFitSelector,
    )

    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    statusless = worker.model_copy(update={"status": None})
    monkeypatch.setattr(selector, "_init_model_parameters", AsyncMock())

    assert await selector.select_candidates([statusless]) == []

    diagnostic = " ".join(selector.get_messages())
    assert diagnostic.count("requires 2 GPUs") == 1
    assert "(num-gpus=2) on a single worker" in diagnostic
    assert "provides more than 0 eligible GPUs" in diagnostic
    assert "GiB of VRAM" in diagnostic
    assert "requires 2 GPUs" not in " ".join(selector.get_notes())


@pytest.mark.parametrize(
    "argv,params,expected",
    [
        (["--num-gpus=2", "--tp-size=1"], [], (2, "num-gpus")),
        (["--num-gpus=4", "--tp-size=2"], [], (4, "num-gpus")),
        (["--tp-size=2"], ["--tp-size=4"], (4, "tp-size")),
        (["--num-gpus=4"], ["--num-gpus=2"], (2, "num-gpus")),
        (["--tp=2"], [], (None, None)),
        (["--num-gpus={{gpu_count}}"], [], (None, None)),
        (["--num-gpus=invalid"], [], (None, None)),
    ],
)
def test_sglang_diffusion_width_parsing(argv, params, expected):
    assert sglang_diffusion_width(argv, params) == expected


@pytest.mark.parametrize("flag", ["--num-gpus=0", "--tp-size=0", "--num-gpus=-1"])
def test_sglang_diffusion_width_rejects_non_positive(flag):
    with pytest.raises(ValueError, match="must be positive"):
        sglang_diffusion_width([flag], [])


@pytest.mark.parametrize(
    "argv,params,expected",
    [
        (["--num-gpus=2", "--ulysses-degree=2"], [], True),
        ([], ["--num-gpus=2", "--ulysses-degree=2"], True),
        (["--ring-degree=2"], [], True),
        (["--enable-cfg-parallel"], [], True),
        (["--enable-cfg-parallel=false"], [], False),
        (["--model-path", "/models/flux"], [], False),
    ],
)
def test_has_sglang_diffusion_parallelism(argv, params, expected):
    assert has_sglang_diffusion_parallelism(argv, params) is expected
