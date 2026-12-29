"""SGLang renders {{gpu_count}} from each Worker's own allocation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from gpustack.policies.resource_view import ResourceView
from gpustack.scheduler import evaluator, scheduler
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.models import BackendEnum, GPUSelector, Model
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.utils.command import find_last_int_parameter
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
    snapshots = {
        worker.id: WorkerPortAvailability(
            worker_id=worker.id, generation=uuid4(), port_range="40000-40063"
        )
        for worker in workers
    }
    monkeypatch.setattr(
        "gpustack.scheduler.port_budget.worker_port_snapshots",
        AsyncMock(return_value=snapshots),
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
        await scheduler.set_sglang_manual_width(session, model, {})
        assert model.gpu_selector.gpus_per_replica == sum(widths)
    candidate, messages = await scheduler.find_candidate(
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
    return candidate, messages, model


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
    candidate, messages, _ = await _select(config, monkeypatch, widths, **options)
    if widths == [4]:
        assert candidate is None
        assert "pp-size" in " ".join(messages)
        return
    assert candidate, messages
    catalog.assert_awaited_once()
    assert candidate.parallelism == {"tp": widths[0], "pp": 2, "dp": 1}
    assert [
        len(w.gpu_indexes) for w in [candidate, *candidate.subordinate_workers]
    ] == widths


@pytest.mark.asyncio
@pytest.mark.parametrize("version_template", [False, True])
@pytest.mark.parametrize("widths", [[1, 1], [2, 2], [1, 1, 1]])
async def test_indirect_local_tp_matches_pipeline_workers(
    config, monkeypatch, catalog, version_template, widths
):
    from tests.worker.backends.test_backend import (
        _set_sglang_pipeline_workers,
        _sglang_command_contract_backend,
    )

    command = "--tp={{LOCAL_TP}} --pp-size=2"
    if version_template:
        catalog.return_value[0].version_configs.root[VERSION].run_command = command
    candidate, messages, model = await _select(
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
        return

    assert candidate, messages
    members = [candidate, *candidate.subordinate_workers]
    assert [len(member.gpu_indexes) for member in members] == widths
    assert candidate.parallelism == {"tp": widths[0], "pp": 2, "dp": 1}

    backend = _sglang_command_contract_backend(None)
    backend._model = model
    backend.inference_backend = catalog.return_value[0]
    _set_sglang_pipeline_workers(backend, len(candidate.gpu_indexes), len(members))
    for rank, member in enumerate(members):
        backend._worker = SimpleNamespace(id=rank + 1, ip=f"10.0.0.{rank + 1}")
        argv, _ = backend._build_command_args(40000, True, rank == 0)
        assert f"--tp={len(member.gpu_indexes)}" in argv
        assert "--tp-size" not in argv
        assert find_last_int_parameter(argv, ["pp-size"], tokenized=True) == 2
        assert find_last_int_parameter(argv, ["nnodes"], tokenized=True) == 2
        assert find_last_int_parameter(argv, ["node-rank"], tokenized=True) == rank


@pytest.mark.asyncio
@pytest.mark.parametrize("default_entrypoint", [False, True])
@pytest.mark.parametrize("widths", [[2], [1, 1, 1], [2, 2]])
async def test_entrypoint_stages_match_worker_command(
    config, monkeypatch, catalog, widths, default_entrypoint
):
    from tests.worker.backends.test_backend import (
        _set_sglang_pipeline_workers,
        _sglang_command_contract_backend,
    )

    definition = catalog.return_value[0]
    version = definition.version_configs.root[VERSION]
    version.run_command = "--tp={{LOCAL_TP}}"
    definition.default_entrypoint = "sglang serve --pp-size=2"
    if not default_entrypoint:
        definition.default_entrypoint = "sglang serve --pp-size=3"
        version.entrypoint = "sglang serve --pipeline-parallel-size 2"

    candidate, messages, model = await _select(
        config, monkeypatch, widths, backend_version=VERSION
    )
    catalog.assert_awaited_once()
    if widths == [2]:
        assert candidate is None
        assert "pp-size=2" in " ".join(messages)
        return

    assert candidate, messages
    members = [candidate, *candidate.subordinate_workers]
    assert [len(member.gpu_indexes) for member in members] == [widths[0]] * 2
    assert candidate.parallelism == {"tp": widths[0], "pp": 2, "dp": 1}
    backend = _sglang_command_contract_backend(None)
    backend._model = model
    backend.inference_backend = definition
    _set_sglang_pipeline_workers(backend, widths[0], len(members))
    entry = backend._get_configured_entrypoint(["sglang", "serve"])
    args, _ = backend._build_command_args(40000, True, True, entrypoint=entry)
    assert f"--tp={widths[0]}" in args
    assert (
        find_last_int_parameter(
            [*entry, *args], ["pp-size", "pipeline-parallel-size"], tokenized=True
        )
        == 2
    )
    assert find_last_int_parameter(args, ["nnodes"], tokenized=True) == 2


@pytest.mark.asyncio
async def test_entrypoint_attention_dp_preserves_pipeline(config, monkeypatch, catalog):
    catalog.return_value[0].default_entrypoint = (
        "sglang serve --dp-size=2 --enable-dp-attention"
    )
    candidate, messages, _ = await _select(
        config, monkeypatch, [2, 2], backend_version=VERSION
    )
    assert candidate, messages
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry,command,parameters,expected",
    [
        ("--pp-size=3", COMMAND, [], 2),
        ("--pp-size=3", "--tp={{gpu_count}}", ["--pp-size=2"], 2),
        ("--pp-size=2", "--tp={{gpu_count}}", ["--tp=1"], None),
        ("--pp-size=2", "--tp={{gpu_count}} --pp-size=1", [], None),
        ("--name 'text --pp-size=2'", "--tp={{gpu_count}}", [], None),
        ("--tp={{gpu_count}} --pp-size=2", "--other={{gpu_count}}", [], None),
    ],
)
async def test_local_tp_entrypoint_precedence(
    catalog, entry, command, parameters, expected
):
    catalog.return_value[0].default_entrypoint = f"sglang serve {entry}"
    model = Model(
        name="entrypoint",
        backend=BackendEnum.SGLANG,
        backend_version=VERSION,
        source="huggingface",
        huggingface_repo_id="test/model",
        run_command=command,
        backend_parameters=parameters,
    )
    _, stages = await scheduler._sglang_placement_model(
        AsyncMock(), model, BackendEnum.SGLANG
    )
    assert stages == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("env,expected", [({}, 2), ({"LOCAL_TP": "2"}, None)])
async def test_family_command_uses_effective_env(monkeypatch, env, expected):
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
    view, stages = await scheduler._sglang_placement_model(
        AsyncMock(), model, BackendEnum.SGLANG
    )
    assert stages == expected
    lookup.assert_awaited_once()
    if expected is None:
        assert view.backend_parameters == ["--tp-size=2", "--pp-size=2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"run_command": "--tp={{gpu_count}} --dp=2"},
        {"run_command": "--tp={{gpu_count}} --pp-size=1 --dp=2"},
        {"run_command": COMMAND + " --dp-size=2"},
        {"backend_version": VERSION},
        {"run_command": COMMAND, "backend_parameters": ["--dp=2"]},
        {
            "run_command": COMMAND + " --dp=1 --enable-dp-attention",
            "backend_parameters": ["--attn-dp-size=2 --data-parallel-size 2"],
        },
    ],
)
@pytest.mark.parametrize(
    "widths,manual", [([2], False), ([1, 1, 1], False), ([2, 2], True)]
)
async def test_local_tp_pipeline_refuses_independent_copies(
    config, monkeypatch, catalog, options, widths, manual
):
    version = catalog.return_value[0].version_configs.root[VERSION]
    version.run_command = "--tp={{LOCAL_TP}} --pipeline-parallel-size=2 --dp=2"
    candidate, messages, _ = await _select(
        config, monkeypatch, widths, manual=manual, **options
    )
    assert candidate is None
    message = " ".join(messages)
    assert "Failed to resolve the SGLang backend launch configuration" not in message
    assert "--dp-size=1" in message
    assert "replicas" in message and "fixed TP" in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,parameters",
    [
        (COMMAND + " --dp=2", ["--dp-size=1"]),
        (COMMAND + " --dp-size=2 --enable-dp-attention", []),
        (COMMAND, ["--dp-size=2", "--enable-dp-attention"]),
        (COMMAND + " --attn-dp-size=2", []),
        (COMMAND + " --name 'text --dp-size=2'", []),
    ],
)
async def test_local_tp_pipeline_keeps_shared_weights(
    config, monkeypatch, catalog, command, parameters
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2, 2],
        run_command=command,
        backend_parameters=parameters,
    )
    assert candidate, messages
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry,parameters,allowed",
    [
        ("--dp-size=2", [], False),
        ("--dp-size=2 --enable-dp-attention", [], True),
        ("--dp-size=2", ["--dp=1"], True),
        ("--dp-size=2 --enable-dp-attention", ["--attn-dp-size=2"], False),
    ],
)
async def test_local_tp_pipeline_checks_effective_dp(
    config, monkeypatch, catalog, entry, parameters, allowed
):
    catalog.return_value[0].default_entrypoint = f"sglang serve {entry}"
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2, 2],
        backend_version=VERSION,
        backend_parameters=parameters,
    )
    if allowed:
        assert candidate, messages
        assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}
    else:
        assert candidate is None
        assert "--dp-size=1" in " ".join(messages)


@pytest.mark.asyncio
async def test_fixed_tp_allows_independent_dp(config, monkeypatch, catalog):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [4],
        run_command=COMMAND + " --dp=2",
        backend_parameters=["--tp=1"],
    )
    assert candidate, messages
    assert len(candidate.gpu_indexes) == 4
    assert candidate.parallelism == {"tp": 1, "pp": 2, "dp": 2}


@pytest.mark.asyncio
async def test_manual_width_defers_local_tp_dp_refusal_to_selection(catalog):
    model = Model(
        name="pool",
        backend=BackendEnum.SGLANG,
        source="huggingface",
        huggingface_repo_id="test/model",
        run_command=COMMAND + " --dp-size=2",
        gpu_selector=GPUSelector(gpu_ids=["a:cuda:0", "b:cuda:0"]),
    )
    session = AsyncMock()
    await scheduler.set_sglang_manual_width(session, model, {}, before_metadata=True)
    assert model.gpu_selector.gpus_per_replica is None
    _, _, errors = await scheduler._sglang_selector_model(
        session, model, BackendEnum.SGLANG, None
    )
    assert "--dp-size=1" in " ".join(errors)

    model.env = {"GPUSTACK_SKIP_GPU_COUNT_CHECK": "1"}
    _, stages, errors = await scheduler._sglang_selector_model(
        session, model, BackendEnum.SGLANG, None
    )
    assert not errors
    assert stages is None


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
    view, stages = await scheduler._sglang_placement_model(
        AsyncMock(), model, BackendEnum.SGLANG
    )
    assert stages is None
    selector = scheduler.build_candidate_selector(
        config,
        view,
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
    candidate, messages, _ = await _select(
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
    candidate, messages, _ = await _select(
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
    candidate, messages, _ = await _select(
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
    candidate, messages, _ = await _select(config, monkeypatch, [4], gib=44, **options)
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
    session = AsyncMock()
    await evaluator.set_default_spec(session, model, [], backend_families={})
    assert model.gpu_selector.gpus_per_replica is None
    catalog.assert_awaited_once()
    model.categories = [category]
    monkeypatch.setattr(
        scheduler, "_evaluate_pretrained_config_core", AsyncMock(return_value=False)
    )
    await scheduler.evaluate_pretrained_config(
        model, session=session, backend_families={}
    )
    assert model.gpu_selector.gpus_per_replica == width


@pytest.mark.asyncio
async def test_local_tp_manual_width_retries_in_session(monkeypatch, catalog):
    session = AsyncMock()
    model = Model(
        name="retry",
        source="huggingface",
        huggingface_repo_id="test/model",
        backend=BackendEnum.SGLANG,
        backend_version=VERSION,
        categories=["llm"],
        gpu_selector=GPUSelector(gpu_ids=["a:cuda:0", "b:cuda:0"]),
    )
    lookup = AsyncMock(side_effect=[TimeoutError(), catalog.return_value[0]])
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)

    with pytest.raises(scheduler.SGLangLaunchUnavailable):
        await scheduler.set_sglang_manual_width(session, model, {})
    assert model.gpu_selector.gpus_per_replica is None
    assert await scheduler.set_sglang_manual_width(session, model, {})
    assert model.gpu_selector.gpus_per_replica == 2
    assert lookup.await_count == 2
    assert all(call.args[0] is session for call in lookup.await_args_list)


@pytest.mark.asyncio
async def test_missing_catalog_does_not_guess_layout(config, monkeypatch, catalog):
    catalog.side_effect = RuntimeError("private details")
    candidate, messages, _ = await _select(
        config, monkeypatch, [4], backend_version=VERSION
    )
    assert candidate is None
    assert "SGLang" in " ".join(messages)
    assert "private details" not in " ".join(messages)


def _stage_workers():
    return [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ]


def _stage_pool(widths, per_replica):
    return GPUSelector(
        gpu_ids=[
            f"{worker.name}:cuda:{index}"
            for worker, width in zip(_stage_workers(), widths)
            for index in range(width)
        ],
        gpus_per_replica=per_replica,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "widths,stages,per_replica,replicas",
    [
        ([2, 2], 2, 2, 1),
        ([2, 2], 2, 2, 2),
        ([2, 2, 2], 3, 3, 1),
        ([2, 1, 2], 2, 4, 1),
        ([2, 2], 2, 4, 1),
        ([2, 2], 2, None, 2),
    ],
)
async def test_manual_stage_pool_split(
    config, monkeypatch, catalog, widths, stages, per_replica, replicas
):
    pool = _stage_pool(widths, per_replica)
    original = pool.model_copy(deep=True)
    candidate, messages, model = await _select(
        config,
        monkeypatch,
        widths,
        run_command=COMMAND.replace("size=2", f"size={stages}"),
        gpu_selector=pool,
        replicas=replicas,
    )
    assert candidate, messages
    assert model.gpu_selector == original
    local = (per_replica or sum(widths)) // stages
    assert candidate.parallelism == {"tp": local, "pp": stages, "dp": 1}
    members = [candidate, *candidate.subordinate_workers]
    assert len(members) == stages
    for member in members:
        assert len(member.gpu_indexes) == local
        assert set(member.computed_resource_claim.vram) == set(member.gpu_indexes)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "widths,per_replica,replicas",
    [
        ([1, 1, 1], None, 1),
        ([2, 2, 2], None, 2),
        ([2, 2], 3, 1),
        ([2], 2, 1),
    ],
)
async def test_manual_stage_pool_width_guidance(
    config, monkeypatch, catalog, widths, per_replica, replicas
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        widths,
        backend_version=VERSION,
        gpu_selector=_stage_pool(widths, per_replica),
        replicas=replicas,
    )
    assert candidate is None
    assert "gpus_per_replica to PP times the number of GPUs per worker" in " ".join(
        messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "distributed,claim_gib,can_place",
    [(True, 50, True), (False, 50, False), (True, 90, False)],
)
async def test_stage_pool_uses_available_pinned_devices(
    config, catalog, distributed, claim_gib, can_place
):
    from tests.policies.candidate_selectors.sglang.test_sglang_free_vram_budget import (
        _selector,
    )

    workers = _stage_workers()
    a, b, c = workers
    selector = _selector(
        config,
        workers,
        {a.name: [0.8], b.name: [0.8]},
        claim_gib << 30,
        0.5,
        run_command=COMMAND,
        distributed_inference_across_workers=distributed,
        replicas=2,
        gpu_selector=_stage_pool([2, 1, 2], 2),
    )
    candidates = await selector.select_candidates(workers)
    assert [len(w.status.gpu_devices) for w in workers] == [2, 2, 2]
    if not can_place:
        assert not candidates
        return
    [candidate] = candidates
    [other] = candidate.subordinate_workers
    placement = {
        candidate.worker.id: candidate.gpu_indexes,
        other.worker_id: other.gpu_indexes,
    }
    assert placement == {a.id: [1], c.id: [0]}
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("limited", [1, 2])
async def test_stage_pool_prefers_workers_with_enough_ram(
    config, catalog, replicas, limited
):
    workers = _stage_workers()
    for worker in workers[:limited]:
        worker.system_reserved.ram = worker.status.memory.total - (2 << 30)
    model = Model(
        name="stage-ram",
        backend=BackendEnum.SGLANG,
        source="huggingface",
        huggingface_repo_id="test/model",
        categories=["llm"],
        distributed_inference_across_workers=True,
        replicas=replicas,
        run_command=COMMAND,
        gpu_selector=_stage_pool([2, 2, 2], 2),
        env={
            "GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30),
            "GPUSTACK_MODEL_RAM_CLAIM": str(30 << 30),
        },
    )
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates(workers)
    if limited == 2 and replicas == 2:
        assert not candidates
        return
    assert candidates, selector.get_messages()
    [candidate] = candidates
    assert candidate.overcommit is (limited == 2)
    if limited == 1:
        [other] = candidate.subordinate_workers
        assert {candidate.worker.id, other.worker_id} == {w.id for w in workers[1:]}


@pytest.mark.asyncio
@pytest.mark.parametrize("replicas", [1, 2])
async def test_stage_pool_prefers_gpus_with_enough_vram(config, catalog, replicas):
    from tests.policies.candidate_selectors.sglang.test_sglang_free_vram_budget import (
        _selector,
    )

    workers = [linux_nvidia_5_a100_80gx2(), linux_nvidia_6_a100_80gx2()]
    for worker in workers:
        worker.status.gpu_devices[0].memory.total = 24 << 30
    selector = _selector(
        config,
        workers,
        {},
        50 << 30,
        0.5,
        run_command=COMMAND,
        replicas=replicas,
        gpu_selector=_stage_pool([2, 2], 2),
    )
    candidates = await selector.select_candidates(workers)
    assert candidates, selector.get_messages()
    [candidate] = candidates
    [other] = candidate.subordinate_workers
    assert candidate.gpu_indexes == other.gpu_indexes == [1]
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [2, 3])
async def test_default_stage_width_respects_distributed_instance_limit(
    config, catalog, monkeypatch, count
):
    from gpustack.schemas.models import DistributedServers
    from tests.utils.model import new_model, new_model_instance

    workers = _stage_workers()[:count]
    model = new_model(
        1,
        "default-width",
        backend=BackendEnum.SGLANG,
        huggingface_repo_id="test/model",
        replicas=2,
        run_command=COMMAND,
        gpu_selector=_stage_pool([2] * count, None),
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
    )
    monkeypatch.setattr(
        evaluator, "get_catalog_spec_by_source_key", AsyncMock(return_value=None)
    )
    await evaluator.set_default_spec(AsyncMock(), model, [], backend_families={})
    assert model.gpu_selector.gpus_per_replica == 2
    selector = scheduler.build_candidate_selector(
        config, model, [], resource_view=ResourceView([])
    )
    [first] = await selector.select_candidates(workers)
    assert first.parallelism == {"tp": 1, "pp": 2, "dp": 1}
    assert not first.overcommit

    instance = new_model_instance(
        1,
        "first",
        model.id,
        worker_id=first.worker.id,
        gpu_indexes=first.gpu_indexes,
        computed_resource_claim=first.computed_resource_claim,
    )
    instance.model = model
    instance.distributed_servers = DistributedServers(
        subordinate_workers=first.subordinate_workers
    )
    selector = scheduler.build_candidate_selector(
        config, model, [instance], resource_view=ResourceView([instance])
    )
    assert not await selector.select_candidates(workers)
    messages = " ".join(selector.get_messages())
    assert "only one distributed SGLang instance" in messages
    assert "gpus_per_replica" not in messages


@pytest.mark.asyncio
@pytest.mark.parametrize("total", [None, 0, -1])
@pytest.mark.parametrize("healthy", [0, 1, 2])
async def test_stage_pool_excludes_gpus_without_usable_memory(
    config, catalog, total, healthy
):
    from tests.policies.candidate_selectors.sglang.test_sglang_free_vram_budget import (
        _selector,
    )

    workers = _stage_workers()
    for worker in workers[healthy:]:
        for gpu in worker.status.gpu_devices:
            if total is None:
                gpu.memory = None
            else:
                gpu.memory.total = total
    selector = _selector(
        config,
        workers,
        {},
        50 << 30,
        0.5,
        run_command=COMMAND,
        gpu_selector=_stage_pool([2, 2, 1], 2),
    )
    candidates = await selector.select_candidates(workers)
    if healthy < 2:
        assert not candidates
        return
    [candidate] = candidates
    [other] = candidate.subordinate_workers
    assert {candidate.worker.id, other.worker_id} == {w.id for w in workers[:2]}
    assert not candidate.overcommit


def _balanced_vram_workers(gpu_counts, vram_gibs):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ][: len(gpu_counts)]
    for worker, count, gib in zip(workers, gpu_counts, vram_gibs):
        # Some fixture workers only include 2 GPUs; clone the first GPU entry when 3 are needed.
        devices = list(worker.status.gpu_devices)
        while len(devices) < count:
            extra = devices[0].model_copy(deep=True)
            extra.index = len(devices)
            devices.append(extra)
        worker.status.gpu_devices = devices[:count]
        for gpu in worker.status.gpu_devices:
            gpu.memory.total = gib << 30
            gpu.memory.used = 0
            gpu.memory.allocated = 0
    return workers


def _balanced_selector(
    config,
    workers,
    *,
    run_command=None,
    backend_parameters=None,
    gpus_per_replica=4,
    extra_env=None,
    used=None,
    instances=None,
    ram_claim_gib=None,
):
    from tests.policies.candidate_selectors.sglang.test_sglang_free_vram_budget import (
        _selector,
    )

    gpu_ids = [
        f"{worker.name}:cuda:{gpu.index}"
        for worker in workers
        for gpu in worker.status.gpu_devices
    ]
    selector = _selector(
        config,
        workers,
        used or {},
        2 << 30,
        0.5,
        run_command=run_command,
        parameters=backend_parameters or [],
        gpu_selector=GPUSelector(gpu_ids=gpu_ids, gpus_per_replica=gpus_per_replica),
    )
    if extra_env:
        selector._model.env.update(extra_env)
    if ram_claim_gib is not None:
        selector._model.env["GPUSTACK_MODEL_RAM_CLAIM"] = str(ram_claim_gib << 30)
        selector._ram_claim = ram_claim_gib << 30
    if instances:
        selector._model_instances = instances
    return selector


def _selected_worker_names(candidate):
    return {
        candidate.worker.name,
        *(sw.worker_name for sw in candidate.subordinate_workers or []),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpu_counts,run_command,backend_parameters",
    [
        ([2, 2, 2], COMMAND, []),
        ([3, 3, 3], COMMAND, []),
        ([2, 2, 2], None, ["--tp=2", "--pp-size=2"]),
    ],
    ids=["local-tp-2gpu", "local-tp-3gpu", "fixed-tp2-pp2"],
)
@pytest.mark.parametrize(
    "vram_gibs,expected_indices",
    [
        ([80, 48, 48], {1, 2}),
        ([80, 80, 48], {0, 1}),
    ],
    ids=["80-48-48", "80-80-48"],
)
async def test_manual_placement_prefers_balanced_vram_workers(
    config,
    catalog,
    gpu_counts,
    run_command,
    backend_parameters,
    vram_gibs,
    expected_indices,
):
    workers = _balanced_vram_workers(gpu_counts, vram_gibs)
    selector = _balanced_selector(
        config,
        workers,
        run_command=run_command,
        backend_parameters=backend_parameters,
        gpus_per_replica=4,
    )
    candidates = await selector.select_candidates(workers)
    assert candidates, selector.get_messages()
    [candidate] = candidates
    assert _selected_worker_names(candidate) == {
        workers[i].name for i in expected_indices
    }
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}
    assert len(candidate.gpu_indexes) == 2
    assert len(candidate.subordinate_workers[0].gpu_indexes) == 2
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpu_counts,run_command,backend_parameters,gpus_per_replica",
    [
        ([2, 2, 2], COMMAND, [], 2),
        ([2, 2, 2], None, ["--tp=1", "--pp-size=4"], 4),
    ],
    ids=["local-tp1", "fixed-tp1-pp4"],
)
async def test_manual_placement_vram_balance_skips_tp1(
    config, catalog, gpu_counts, run_command, backend_parameters, gpus_per_replica
):
    workers = _balanced_vram_workers(gpu_counts, [80, 48, 48])
    selector = _balanced_selector(
        config,
        workers,
        run_command=run_command,
        backend_parameters=backend_parameters,
        gpus_per_replica=gpus_per_replica,
    )
    [candidate] = await selector.select_candidates(workers)
    assert _selected_worker_names(candidate) == {workers[0].name, workers[1].name}
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpu_counts,run_command,backend_parameters",
    [
        ([2, 2, 2], COMMAND, []),
        ([3, 3, 3], COMMAND, []),
        ([2, 2, 2], None, ["--tp=2", "--pp-size=2"]),
    ],
    ids=["local-tp-2gpu", "local-tp-3gpu", "fixed-tp2-pp2"],
)
async def test_manual_placement_vram_balance_respects_check_disabled(
    config, catalog, gpu_counts, run_command, backend_parameters
):
    workers = _balanced_vram_workers(gpu_counts, [80, 48, 48])
    selector = _balanced_selector(
        config,
        workers,
        run_command=run_command,
        backend_parameters=backend_parameters,
        gpus_per_replica=4,
        extra_env={"SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false"},
    )
    [candidate] = await selector.select_candidates(workers)
    assert _selected_worker_names(candidate) == {workers[0].name, workers[1].name}
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("vram_gibs", [[80, 48], [80, 48, 24]])
async def test_manual_placement_vram_balance_falls_back_when_no_balanced_group(
    config, catalog, vram_gibs
):
    workers = _balanced_vram_workers([2] * len(vram_gibs), vram_gibs)
    selector = _balanced_selector(
        config,
        workers,
        run_command=COMMAND,
        gpus_per_replica=4,
    )
    [candidate] = await selector.select_candidates(workers)
    assert _selected_worker_names(candidate) == {workers[0].name, workers[1].name}
    assert not candidate.overcommit


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_count", [2, 3])
async def test_manual_placement_vram_balance_falls_back_when_balanced_peer_lacks_ram(
    config, catalog, gpu_count
):
    workers = _balanced_vram_workers([gpu_count] * 3, [80, 48, 48])
    workers[2].system_reserved.ram = workers[2].status.memory.total - (2 << 30)
    selector = _balanced_selector(
        config,
        workers,
        run_command=COMMAND,
        gpus_per_replica=4,
        ram_claim_gib=30,
    )
    [candidate] = await selector.select_candidates(workers)
    assert _selected_worker_names(candidate) == {workers[0].name, workers[1].name}
    assert not candidate.overcommit


@pytest.mark.asyncio
async def test_manual_placement_vram_balance_uses_allocatable_vram(config, catalog):
    # Worker A has 80 GiB total but 40% used -> 48 GiB allocatable, matching B and C.
    workers = _balanced_vram_workers([2, 2, 2], [80, 48, 48])
    selector = _balanced_selector(
        config,
        workers,
        run_command=COMMAND,
        gpus_per_replica=4,
        used={workers[0].name: [0.4, 0.4]},
    )
    [candidate] = await selector.select_candidates(workers)
    assert _selected_worker_names(candidate) == {workers[0].name, workers[1].name}
    assert not candidate.overcommit


@pytest.mark.asyncio
async def test_manual_placement_vram_balance_skips_busy_distributed_peer(
    config, catalog
):
    from gpustack.schemas.models import (
        DistributedServers,
        ModelInstanceSubordinateWorker,
    )
    from tests.utils.model import new_model, new_model_instance

    workers = _balanced_vram_workers([2, 2, 2], [80, 48, 48])
    existing_model = new_model(
        99,
        "other-dist",
        backend=BackendEnum.SGLANG,
        huggingface_repo_id="test/other",
    )
    busy = new_model_instance(
        99,
        "busy-inst",
        existing_model.id,
        worker_id=workers[2].id,
        gpu_indexes=[],
    )
    busy.model = existing_model
    busy.distributed_servers = DistributedServers(
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=999,
                worker_ip="10.0.0.99",
                total_gpus=1,
                gpu_indexes=[0],
            )
        ]
    )
    selector = _balanced_selector(
        config,
        workers,
        run_command=COMMAND,
        gpus_per_replica=4,
        instances=[busy],
    )
    [candidate] = await selector.select_candidates(workers)
    assert _selected_worker_names(candidate) == {workers[0].name, workers[1].name}
    assert not candidate.overcommit
    assert not any("only one distributed" in msg for msg in selector.get_messages())


@pytest.mark.asyncio
async def test_manual_placement_vram_balance_rejects_infeasible_balanced_group(
    config, catalog
):
    workers = _balanced_vram_workers([3, 2, 2], [80, 48, 48])
    for worker in workers[1:]:
        worker.system_reserved.ram = worker.status.memory.total - (2 << 30)
    selector = _balanced_selector(
        config,
        workers,
        backend_parameters=["--tp=2", "--pp-size=2"],
        gpus_per_replica=4,
        ram_claim_gib=30,
    )
    candidates = await selector.select_candidates(workers)
    assert candidates == []


def test_manual_placement_vram_balance_defensive_none_vram_and_missing_worker(
    config, catalog, monkeypatch
):
    from dataclasses import replace

    from gpustack.policies.base import (
        Allocatable,
        ModelInstanceScheduleCandidate,
    )
    from gpustack.policies.candidate_selectors.base_candidate_selector import (
        RequestEstimateUsage,
    )
    from gpustack.schemas.models import (
        ComputedResourceClaim,
        ModelInstanceSubordinateWorker,
    )

    workers = _balanced_vram_workers([2, 2], [48, 48])
    selector = _balanced_selector(
        config,
        workers,
        backend_parameters=["--tp=2", "--pp-size=2"],
        gpus_per_replica=4,
    )
    workers_by_id = {w.id: w for w in workers}
    missing_candidate = ModelInstanceScheduleCandidate(
        worker=workers[0],
        gpu_indexes=[0, 1],
        computed_resource_claim=ComputedResourceClaim(vram={0: 2 << 30, 1: 2 << 30}),
        subordinate_workers=[
            ModelInstanceSubordinateWorker(
                worker_id=99999,
                worker_name="missing",
                worker_ip="10.0.0.99",
                total_gpus=2,
                gpu_indexes=[0, 1],
                computed_resource_claim=ComputedResourceClaim(
                    vram={0: 2 << 30, 1: 2 << 30}
                ),
            )
        ],
    )
    request = RequestEstimateUsage(ram=0, vram=4 << 30)
    assert selector._candidate_members(missing_candidate, workers_by_id) is None
    assert (
        selector._candidate_has_similar_vram(missing_candidate, workers_by_id) is False
    )
    assert selector._manual_candidate_rank(
        missing_candidate, workers_by_id, 0.5, request
    ) == (False, False, 0)

    valid_candidate = replace(
        missing_candidate,
        subordinate_workers=[
            missing_candidate.subordinate_workers[0].model_copy(
                update={"worker_id": workers[1].id, "worker_name": workers[1].name}
            )
        ],
    )
    monkeypatch.setattr(
        selector,
        "get_worker_allocatable_resource",
        lambda worker, gpu_type: Allocatable(vram=None, ram=0),
    )
    assert selector._candidate_has_similar_vram(valid_candidate, workers_by_id) is False
    assert selector._manual_candidate_rank(
        valid_candidate, workers_by_id, 0.5, request
    ) == (False, False, 0)
