"""SGLang renders {{gpu_count}} from each Worker's own allocation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import evaluator, scheduler
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import BackendEnum, GPUSelector, Model
from tests.fixtures.workers.fixtures import (
    linux_nvidia_4_4080_16gx4,
    linux_nvidia_5_a100_80gx2,
    linux_nvidia_6_a100_80gx2,
    linux_nvidia_7_a100_80gx2,
)

COMMAND = "--tp={{gpu_count}} --pp-size=2"
VERSION = "0.5.22-custom"


@pytest.fixture
def catalog(monkeypatch):
    definition = InferenceBackend(
        backend_name=BackendEnum.SGLANG,
        is_built_in=True,
        default_version=VERSION,
        version_configs=VersionConfigDict(
            root={VERSION: {"image_name": "example/sglang", "run_command": COMMAND}}
        ),
    )
    lookup = AsyncMock(return_value=[definition])
    monkeypatch.setattr(InferenceBackend, "cached_all", lookup)
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector."
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=SimpleNamespace(num_attention_heads=8)),
    )
    monkeypatch.setattr(
        "gpustack.scheduler.port_budget.CacheServiceInstance.all_by_fields",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)
    return lookup


async def _select(config, monkeypatch, widths, *, manual=False, gib=2, **options):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ][: len(widths)]
    if widths == [4]:
        workers = [linux_nvidia_4_4080_16gx4()]
    for worker, width in zip(workers, widths):
        worker.status.gpu_devices = worker.status.gpu_devices[:width]
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(return_value=(workers, [])),
    )
    if manual:
        ids = [
            f"{worker.name}:cuda:{gpu.index}"
            for worker in workers
            for gpu in worker.status.gpu_devices
        ]
        options["gpu_selector"] = GPUSelector(
            gpu_ids=ids, gpus_per_replica=None if manual == "infer" else len(ids)
        )
    model = Model(
        name="local-tp",
        source="huggingface",
        huggingface_repo_id="test/model",
        categories=["llm"],
        backend=BackendEnum.SGLANG,
        distributed_inference_across_workers=True,
        env={
            "GPUSTACK_MODEL_VRAM_CLAIM": str(gib << 30),
            "gpu_count": "7",
            "PP": "3",
            "LOCAL_TP": "{{gpu_count}}",
            "LAYOUT": "--tp={{gpu_count}} --pp-size=2",
        },
        **options,
    )
    session = AsyncMock()
    session.in_transaction = lambda: False
    if manual == "infer":
        await scheduler.set_placement_gpus_per_replica(
            model, backend_family=BackendEnum.SGLANG
        )
        assert model.gpu_selector.gpus_per_replica == sum(widths)
    result = await scheduler.find_candidate(
        session,
        config,
        model,
        workers,
        [],
        resource_view=ResourceView([]),
        backend_families={},
        families_by_owner={},
    )
    assert model.run_command == options.get("run_command")
    assert (model.backend_parameters or []) == options.get("backend_parameters", [])
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"run_command": COMMAND},
        {"backend_version": VERSION},
        {"backend_version": ""},
        {"backend_version": None},
    ],
)
@pytest.mark.parametrize("widths", [[4], [1, 1], [2, 2]])
async def test_local_tp_requires_one_worker_per_stage(
    config, monkeypatch, catalog, widths, options
):
    candidate, messages = await _select(config, monkeypatch, widths, **options)
    if widths == [4]:
        assert candidate is None
        assert "pp-size" in " ".join(messages)
        return
    assert candidate, messages
    assert candidate.parallelism == {"tp": widths[0], "pp": 2, "dp": 1}
    assert [
        len(w.gpu_indexes) for w in [candidate, *candidate.subordinate_workers]
    ] == widths


@pytest.mark.asyncio
@pytest.mark.parametrize("version_template", [False, True])
@pytest.mark.parametrize("widths", [[2, 2], [1, 1, 1]])
async def test_indirect_local_tp_matches_pipeline_workers(
    config, monkeypatch, catalog, version_template, widths
):
    command = "--tp={{LOCAL_TP}} --pp-size=2"
    if version_template:
        catalog.return_value[0].version_configs.root[VERSION].run_command = command
    candidate, messages = await _select(
        config,
        monkeypatch,
        widths,
        manual=True,
        run_command=None if version_template else command,
        backend_version=VERSION,
    )
    if len(widths) == 3:
        assert candidate is None
        assert messages
    else:
        assert candidate, messages
        assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("env,expected", [({}, 2), ({"LOCAL_TP": "2"}, None)])
async def test_family_command_uses_inherited_env_only_when_needed(
    monkeypatch, env, expected
):
    model = Model(
        name="family",
        backend="custom-sglang",
        source="huggingface",
        huggingface_repo_id="test/model",
        categories=["llm"],
        run_command="--model-path {{model_path}} --tp={{LOCAL_TP}} --pp-size=2",
        env=env,
    )
    lookup = AsyncMock(
        return_value=InferenceBackend(
            backend_name=model.backend, default_env={"LOCAL_TP": "{{gpu_count}}"}
        )
    )
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)
    stages = await scheduler._sglang_pipeline_stages(
        AsyncMock(), model, BackendEnum.SGLANG, None
    )
    assert stages == expected
    assert lookup.await_count == (1 if expected else 0)


@pytest.mark.asyncio
async def test_standalone_selector_infers_local_stages(config, catalog):
    model = Model(
        name="standalone",
        backend=BackendEnum.SGLANG,
        source="huggingface",
        huggingface_repo_id="test/model",
        categories=["llm"],
        run_command=COMMAND,
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
    )
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates([linux_nvidia_5_a100_80gx2()])
    assert not candidates
    assert "pp-size=2" in " ".join(selector.get_messages())


@pytest.mark.asyncio
async def test_family_pp_override_survives_selector_construction(
    config, monkeypatch, catalog
):
    model = Model(
        name="family",
        backend="custom-sglang",
        source="huggingface",
        huggingface_repo_id="test/model",
        categories=["llm"],
        run_command="--tp={{LOCAL_TP}} --pp-size=2 {{EXTRA}}",
        env={"LOCAL_TP": "{{gpu_count}}", "GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
    )
    definition = InferenceBackend(
        backend_name=model.backend, default_env={"EXTRA": "--pp-size=1"}
    )
    monkeypatch.setattr(
        evaluator, "load_backend_definition", AsyncMock(return_value=definition)
    )
    stages = await scheduler._sglang_pipeline_stages(
        AsyncMock(), model, BackendEnum.SGLANG, None
    )
    assert stages is None
    selector = scheduler.build_candidate_selector(
        config,
        model,
        [],
        backend_family=BackendEnum.SGLANG,
        sglang_local_tp_stages=stages,
        resource_view=ResourceView([]),
    )
    candidates = await selector.select_candidates([linux_nvidia_5_a100_80gx2()])
    assert candidates
    assert not candidates[0].subordinate_workers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,params,manual,expected",
    [
        (
            "--tensor-parallel-size {{gpu_count}} --pipeline-parallel-size={{PP}}",
            [],
            False,
            (2, 3),
        ),
        (COMMAND, ["--nnodes=2"], False, (2, 2)),
        (COMMAND, [], True, (2, 2)),
        (COMMAND + " --node-rank=0", [], False, (2, 2)),
        (COMMAND, ["--pipeline-parallel-size 3"], False, (2, 3)),
        (COMMAND, ["--dp=1"], False, (2, 2)),
        (COMMAND, ["--dp=01"], False, (2, 2)),
        ("--tp={{LOCAL_TP}} --pp-size=2", [], False, (2, 2)),
        ("{{LAYOUT}}", [], False, (2, 2)),
        ("--tp={{LOCAL_TP}} --pp-size=2", ["--tp=1 --pp-size=1"], False, (1, 1)),
        (COMMAND, ["--pp-size=2 --chat-template='x --node-rank=0'"], False, (2, 2)),
        ("--tp={{gpu_count}} --pp-size=1", [], False, (1, 1)),
        (COMMAND, ["--tp-size=1 --pp-size=1"], False, (1, 1)),
        ("--tp={{gpu_count}}", [], False, (1, 1)),
        ("--chat-template 'x --tp={{gpu_count}} --pp-size=2'", [], False, (1, 1)),
        ("--tp=2 --pp-size=1", ["--tp-size=2"], False, (2, 1)),
    ],
)
async def test_model_command_takes_precedence(
    config, monkeypatch, catalog, command, params, manual, expected
):
    tp, pp = expected
    candidate, messages = await _select(
        config,
        monkeypatch,
        [2, 2] if manual else [2, 2, 2],
        run_command=command,
        backend_version=VERSION,
        backend_parameters=params,
        manual=manual,
    )
    assert candidate, messages
    assert candidate.parallelism == {"tp": tp, "pp": pp, "dp": 1}
    assert len(candidate.subordinate_workers or []) == pp - 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "widths,options",
    [
        ([2, 2], {"backend_parameters": ["--node-rank=0"]}),
        ([2, 1], {"manual": True}),
        ([2, 2], {"backend_parameters": ["--nnodes=1"]}),
    ],
)
async def test_local_tp_rejects_incompatible_topology(
    config, monkeypatch, catalog, widths, options
):
    candidate, messages = await _select(
        config, monkeypatch, widths, run_command=COMMAND, **options
    )
    assert candidate is None
    assert messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "widths,options",
    [
        ([1, 1], {"backend_version": VERSION, "backend_parameters": ["--dp=1"]}),
        (
            [1, 1, 1],
            {
                "run_command": "--tp={{gpu_count}}",
                "backend_parameters": ["--pp-size=3"],
            },
        ),
        ([2, 2], {"run_command": COMMAND, "backend_parameters": ["--pp-size=2"]}),
    ],
)
async def test_unpinned_stage_pools(config, monkeypatch, catalog, widths, options):
    candidate, messages = await _select(
        config, monkeypatch, widths, manual="infer", **options
    )
    assert candidate, messages
    assert candidate.parallelism == {"tp": widths[0], "pp": len(widths), "dp": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options", [{"run_command": COMMAND}, {"backend_version": VERSION}]
)
async def test_full_worker_still_cannot_host_two_local_stages(
    config, monkeypatch, catalog, options
):
    candidate, messages = await _select(config, monkeypatch, [4], gib=44, **options)
    assert candidate is None
    assert "pp-size" in " ".join(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("category,width", [("image", 1), ("video", 1), ("llm", 2)])
async def test_unclassified_manual_pool_waits_for_metadata(
    monkeypatch, catalog, category, width
):
    model = Model(
        name="pending",
        source="huggingface",
        huggingface_repo_id="test/model",
        backend=BackendEnum.SGLANG,
        backend_version=VERSION,
        backend_parameters=["--dp=1"],
        gpu_selector=GPUSelector(gpu_ids=["a:cuda:0", "b:cuda:0"]),
        categories=[],
    )
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    await evaluator.set_default_spec(AsyncMock(), model, [], backend_families={})
    assert model.gpu_selector.gpus_per_replica is None
    model.categories = [category]
    await scheduler.set_placement_gpus_per_replica(
        model, backend_family=BackendEnum.SGLANG
    )
    assert model.gpu_selector.gpus_per_replica == width


@pytest.mark.asyncio
async def test_missing_catalog_does_not_guess_layout(config, monkeypatch, catalog):
    catalog.side_effect = RuntimeError("private details")
    candidate, messages = await _select(
        config, monkeypatch, [4], backend_version=VERSION
    )
    assert candidate is None
    assert "SGLang" in " ".join(messages)
    assert "private details" not in " ".join(messages)
