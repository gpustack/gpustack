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
from gpustack.utils.model_instance_workers import SGLANG_MULTI_NODE_DP_ERROR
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


async def _select(
    config,
    monkeypatch,
    widths,
    *,
    manual=False,
    gib=2,
    distributed=True,
    gpu_gib=None,
    bound=True,
    **options,
):
    workers = [
        linux_nvidia_5_a100_80gx2(),
        linux_nvidia_6_a100_80gx2(),
        linux_nvidia_7_a100_80gx2(),
    ][: len(widths)]
    if widths == [4]:
        workers = [linux_nvidia_4_4080_16gx4()]
    for worker, width in zip(workers, widths):
        worker.system_principal_id = worker.id if bound else None
        if width > len(worker.status.gpu_devices):
            worker.status.gpu_devices = linux_nvidia_4_4080_16gx4().status.gpu_devices
        worker.status.gpu_devices = worker.status.gpu_devices[:width]
        if gpu_gib:
            for gpu in worker.status.gpu_devices:
                gpu.memory.total = gpu_gib << 30
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(side_effect=lambda candidates: (candidates, [])),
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
        distributed_inference_across_workers=distributed,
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
    "image,overrides,managed",
    [
        ("gpustack/runner:cuda13.0-sglang1.0.0", [], True),
        ("gpustack/runner:cuda13.0-sglang1.0.0", ["--dp=1"], False),
        ("vendor/sglang:unknown", [], False),
    ],
)
async def test_sglang_preview_requires_bound_workers_only_for_managed_routing(
    config, monkeypatch, catalog, image, overrides, managed
):
    version = catalog.return_value[0].version_configs.root[VERSION]
    version.image_name = image
    version.run_command = "--dp-size=2"
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2],
        bound=False,
        backend_version=VERSION,
        backend_parameters=overrides,
    )
    assert bool(candidate) == (not managed), messages
    assert ("bound Worker identity" in " ".join(messages)) == managed
    catalog.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,parameters,expected",
    [
        ("--tp=4", [], 0.638),
        ("--tp=4 --cuda-graph-bs-decode 1 8 4", [], 0.844),
        ('--tp=4 --cuda-graph-config={"decode": {"max_bs": 8}}', [], 0.844),
        ("--tp=4 --mem-fraction-static 0.75", [], 0.75),
        ("--tp=4 --mem-fraction-static 0.75", ["--mem-fraction-static=0.7"], 0.7),
        (
            "--tp=4 --chat-template='text --mem-fraction-static=0.75'",
            ["--cuda-graph-max-bs-decode=8"],
            0.844,
        ),
    ],
)
async def test_sglang_memory_budget_uses_launch_order(
    config, monkeypatch, catalog, command, parameters, expected
):
    version = catalog.return_value[0].version_configs.root[VERSION]
    version.entrypoint = "sglang serve --cuda-graph-max-bs-decode=512"
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [4],
        gpu_gib=48,
        backend_version=VERSION,
        run_command=command,
        backend_parameters=["--attn-dp-size=4", *parameters],
    )
    assert candidate, messages
    claim = candidate.computed_resource_claim
    assert claim.vram_utilization == expected
    assert claim.vram == {index: int((48 << 30) * expected) for index in range(4)}


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("bs", [598, 1024])
async def test_sglang_memory_budget_exhausted_by_graphs(
    config, monkeypatch, catalog, manual, bs
):
    # At BS 598 the fraction rounds to -0.0, which must not waive the VRAM check.
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [4],
        manual=manual,
        gpu_gib=16,
        backend_version="1.0.0",
        run_command=f"--tp=4 --attn-dp-size=4 --cuda-graph-max-bs-decode={bs}",
    )
    assert candidate is None, messages
    message = " ".join(messages)
    assert "no VRAM" in message and "CUDA Graph" in message
    assert "providing -" not in message


@pytest.mark.asyncio
async def test_sglang_graph_budget_respects_explicit_fraction(
    config, monkeypatch, catalog
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [4],
        gpu_gib=16,
        backend_version="1.0.0",
        run_command="--tp=4 --attn-dp-size=4 --cuda-graph-max-bs-decode=1024",
        backend_parameters=["--mem-fraction-static=0.5"],
    )
    assert candidate, messages
    assert candidate.computed_resource_claim.vram_utilization == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sizes,small_index,selection,expected",
    [
        ({"a": (4, 16), "b": (4, 48)}, None, "auto", {"b": {0, 1, 2, 3}}),
        ({"a": (4, 16), "b": (4, 48)}, None, "pool", {"b": {0, 1, 2, 3}}),
        ({"a": (3, 48), "b": (2, 48)}, 0, "auto", {"a": {1, 2}, "b": {0, 1}}),
        ({"a": (3, 48), "b": (2, 48)}, 0, "pool", {"a": {1, 2}, "b": {0, 1}}),
        ({"a": (3, 48), "b": (3, 48)}, 0, "pool", {"a": {1, 2}, "b": {0, 1}}),
        ({"a": (4, 48), "b": (4, 48)}, 0, "pinned", None),
    ],
)
async def test_sglang_graph_budget_keeps_larger_gpus(
    config, catalog, sizes, small_index, selection, expected
):
    from gpustack.policies.candidate_selectors import SGLangResourceFitSelector
    from tests.policies.candidate_selectors.sglang.test_sglang_free_vram_budget import (
        _gpu_ids,
        _placement,
        _workers_of,
    )

    workers = _workers_of(sizes)
    if small_index is not None:
        workers[0].status.gpu_devices[small_index].memory.total = 16 << 30
    inventory = _gpu_ids(workers)
    # A fixed selection cannot borrow cards from an unselected Worker.
    ids = _gpu_ids(workers[:1]) if selection == "pinned" else inventory
    model = Model(
        name="mixed",
        source="huggingface",
        huggingface_repo_id="test/model",
        categories=["llm"],
        backend=BackendEnum.SGLANG,
        backend_version="1.0.0",
        backend_parameters=[
            "--tp=4",
            "--attn-dp-size=4",
            "--cuda-graph-max-bs-decode=1024",
        ],
        distributed_inference_across_workers=True,
        gpu_selector=(
            GPUSelector(gpu_ids=ids, gpus_per_replica=4)
            if selection != "auto"
            else None
        ),
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
    )
    selector = SGLangResourceFitSelector(
        config, model, [], resource_view=ResourceView([])
    )
    candidates = await selector.select_candidates(workers)
    assert sorted(_gpu_ids(workers)) == sorted(inventory)
    if model.gpu_selector:
        assert model.gpu_selector.gpu_ids == ids
    if expected is None:
        assert not candidates
        assert "no VRAM" in " ".join(selector.get_messages())
        return

    assert len(candidates) == 1, selector.get_messages()
    candidate = candidates[0]
    assert {
        name: set(claim) for name, claim in _placement(candidate).items()
    } == expected
    for member in [candidate, *(candidate.subordinate_workers or [])]:
        claim = member.computed_resource_claim
        assert 0 < claim.vram_utilization < 1
        assert set(claim.vram) == set(member.gpu_indexes)
        assert set(claim.vram.values()) == {int((48 << 30) * claim.vram_utilization)}


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.5.13", VERSION])
async def test_sglang_memory_budget_for_legacy_command(
    config, monkeypatch, catalog, version
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [4],
        gpu_gib=48,
        backend_version=version,
        run_command="--tp=4 --dp=4 --enable-dp-attention --cuda-graph-max-bs=512",
    )
    assert candidate, messages
    assert candidate.parallelism == {"tp": 4, "pp": 1, "dp": 1, "attention_dp": 4}
    assert candidate.computed_resource_claim.vram_utilization == 0.646


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [False, True])
async def test_sglang_pd_role_budget(config, monkeypatch, catalog, bound):
    from gpustack.scheduler.group_capacity import GroupCapacity
    from gpustack.schemas.models import RoleSpec

    worker = linux_nvidia_4_4080_16gx4()
    for gpu in worker.status.gpu_devices:
        gpu.memory.total = 48 << 30
    monkeypatch.setattr(
        scheduler.WorkerFilterChain, "filter", AsyncMock(return_value=([worker], []))
    )
    model = Model(
        id=1,
        name="pd",
        source="huggingface",
        huggingface_repo_id="test/model",
        categories=["llm"],
        backend=BackendEnum.SGLANG,
        backend_version="1.0.0",
        env={"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30)},
        backend_parameters=["--tp=4", "--attn-dp-size=4"],
        roles=[RoleSpec(name="prefill"), RoleSpec(name="decode")],
    )
    entry = ["sglang", "serve", "--cuda-graph-max-bs-decode=512"]
    if bound:
        model._frozen_pd_entrypoints = {role.name: entry for role in model.roles}
    else:
        catalog.return_value[0].version_configs = VersionConfigDict(
            root={"1.0.0": {"entrypoint": " ".join(entry)}}
        )
    capacity = GroupCapacity(
        config, model, [worker], [], session=AsyncMock(), resource_view=ResourceView([])
    )
    for role, expected in [("prefill", 0.846), ("decode", 0.708)]:
        assert await capacity(role, [worker.id], []) == {worker.id: 1}
        (candidate,) = await capacity.commit(role, [worker.id], [])
        assert candidate.computed_resource_claim.vram_utilization == expected
    assert model.backend_parameters == ["--tp=4", "--attn-dp-size=4"]
    assert catalog.await_count == (0 if bound else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_sglang_distributed_fraction_reaches_all_workers(
    config, monkeypatch, catalog, manual
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2, 2],
        manual=manual,
        gpu_gib=48,
        run_command="--tp=2 --pp-size=2 --cuda-graph-max-bs-decode=512",
        backend_version="1.0.0",
    )
    assert candidate, messages
    assert len(candidate.subordinate_workers) == 1
    for member in [candidate, *candidate.subordinate_workers]:
        claim = member.computed_resource_claim
        assert claim.vram_utilization
        assert set(claim.vram.values()) == {int((48 << 30) * claim.vram_utilization)}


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
@pytest.mark.parametrize(
    "version", ["0.5.15", "0.5.22", "0.5.23", VERSION, "1.0.0-custom", None, "1.0.0"]
)
async def test_fixed_tp_independent_dp_requires_one_worker(
    config, monkeypatch, catalog, version
):
    catalog.return_value[0].version_configs.root[VERSION].run_command = None
    options = dict(
        backend_version=version,
        backend_parameters=["--tp=1", "--pp-size=2", "--dp-size=2"],
    )
    candidate, messages, _ = await _select(config, monkeypatch, [2, 2], **options)
    assert candidate is None
    assert SGLANG_MULTI_NODE_DP_ERROR in " ".join(messages)

    candidate, messages, _ = await _select(config, monkeypatch, [4], **options)
    assert candidate, messages
    assert candidate.parallelism == {"tp": 1, "pp": 2, "dp": 2}
    assert not candidate.validation_warnings


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy", ["--policy=cache_aware", "--dp-rank-policy=least_tokens"]
)
async def test_sglang_publisher_budget_rejects_spanning_preview(
    config, monkeypatch, catalog, policy
):
    catalog.return_value[0].version_configs.root[VERSION].run_command = None
    options = dict(
        backend_version="1.0.0",
        backend_parameters=["--tp=2", "--attn-dp-size=2", policy],
    )
    candidate, messages, _ = await _select(config, monkeypatch, [1, 1], **options)
    assert candidate is None
    assert "one worker" in " ".join(messages)

    candidate, messages, _ = await _select(config, monkeypatch, [2], **options)
    assert candidate, messages
    assert len(candidate.planned_ports) == (
        18 if policy == "--policy=cache_aware" else 20
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,parameters",
    [
        ("--tp=2 --dp-size=2", []),
        ("--tp=2 --data-parallel-size 2 --nnodes=2", []),
        ("--nnodes=2", ["--tp=2", "--dp=2"]),
    ],
)
@pytest.mark.parametrize("mode", ["strict", "warn"])
async def test_independent_dp_in_command_checks_worker_count(
    config, monkeypatch, catalog, command, parameters, mode
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2, 2],
        run_command=command,
        backend_version=VERSION,
        backend_parameters=parameters,
        scheduler_validation=mode,
    )
    if mode == "strict":
        assert candidate is None
        assert SGLANG_MULTI_NODE_DP_ERROR in " ".join(messages)
    else:
        assert candidate, messages
        assert candidate.validation_warnings == [SGLANG_MULTI_NODE_DP_ERROR]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides,accepted",
    [([], False), (["--nnodes=1"], True)],
)
async def test_sglang_command_nodes_respect_explicit_overrides(
    config, monkeypatch, catalog, overrides, accepted
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [4],
        run_command="--nnodes 2",
        backend_version="0.5.15",
        backend_parameters=["--tp=2", "--dp=2", *overrides],
    )
    assert bool(candidate) == accepted, messages
    if not accepted:
        assert SGLANG_MULTI_NODE_DP_ERROR in " ".join(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,parameters,expected",
    [
        ("--tp=2 --pp-size=2 --dp=2", ["--dp-size=1"], {"tp": 2, "pp": 2, "dp": 1}),
        (
            "--enable-dp-attention",
            ["--tp=2", "--pp-size=2", "--dp-size=2"],
            {"tp": 2, "pp": 2, "dp": 1, "attention_dp": 2},
        ),
    ],
)
async def test_cross_worker_dp_uses_effective_weight_copies(
    config, monkeypatch, catalog, command, parameters, expected
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2, 2],
        run_command=command,
        backend_version="0.5.15",
        backend_parameters=parameters,
    )
    assert candidate, messages
    assert candidate.parallelism == expected
    assert not candidate.validation_warnings


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    ["parameters", "command", "version_command", "version_entry", "default_entry"],
)
@pytest.mark.parametrize("mode", ["strict", "warn"])
async def test_scheduler_checks_removed_flag_in_each_launch_source(
    config, monkeypatch, catalog, source, mode
):
    flag = "--enable-dp-attention"
    definition = catalog.return_value[0]
    version = definition.version_configs.root.pop(VERSION)
    definition.version_configs.root["1.0.0"] = version
    version.run_command = flag if source == "version_command" else None
    if source == "version_entry":
        version.entrypoint = f"sglang serve {flag}"
    if source == "default_entry":
        definition.default_entrypoint = f"sglang serve {flag}"
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2],
        backend_version="1.0.0",
        run_command=flag if source == "command" else None,
        backend_parameters=[flag] if source == "parameters" else [],
        scheduler_validation=mode,
    )
    if mode == "strict":
        assert candidate is None
        assert flag in " ".join(messages)
    else:
        assert candidate, messages
        assert len(candidate.validation_warnings) == 1
        assert flag in candidate.validation_warnings[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.5.22", "1.0.0"])
@pytest.mark.parametrize(
    "command,parameters,accepted",
    [
        ("--attn-dp-size=4", ["--tp=2"], False),
        ("--tp={{gpu_count}} --dp=2 --attn-dp-size=2", [], False),
        ("--tp=2 --attn-cp-size=2", ["--attn-dp-size=2"], False),
        ("--tp=2 --attn-cp-size=4", ["--attention-context-parallel-size=2"], True),
        ("--tp=2 --enable-prefill-cp --cp-strategy=zigzag --attn-cp-size=4", [], True),
        (COMMAND + " --attention-context-parallel-size=4", [], False),
        (COMMAND + " --attn-cp-size=2", [], True),
    ],
)
async def test_attention_command_uses_effective_tp(
    config, monkeypatch, catalog, command, parameters, accepted, version
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2, 2],
        run_command=command,
        backend_version=version,
        backend_parameters=parameters,
    )
    assert bool(candidate) == accepted, messages
    if accepted:
        assert candidate.parallelism["tp"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.5.15", "0.5.23", VERSION])
async def test_legacy_dp_command_keeps_automatic_tp(
    config, monkeypatch, catalog, version
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [4],
        manual=True,
        backend_version=version,
        run_command="--dp=2 --enable-dp-attention",
    )
    assert candidate, messages
    assert candidate.parallelism["tp"] == 4
    assert candidate.parallelism["dp"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.5.23", "1.0.0"])
async def test_legacy_command_dp_is_the_attention_width(
    config, monkeypatch, catalog, version
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2],
        run_command="--tp=2 --dp=4 --enable-dp-attention",
        backend_version=version,
    )
    assert candidate is None
    expected = "--attn-dp-size 4" if version == "1.0.0" else "must be divisible"
    assert expected in " ".join(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,parameters,reason",
    [
        ("--attn-cp-size={{CP}}", ["--tp=2"], "must be divisible"),
        ("--data-parallel-size 2", ["--tp=2"], "cannot combine"),
        ("--tp=4 --attn-cp-size=4", ["--dp=1"], "must be divisible"),
        ("--tp=8 --pp-size=2", [], None),
    ],
)
async def test_bound_attention_uses_role_command_and_entrypoint(
    config, catalog, command, parameters, reason
):
    from gpustack.schemas.models import RoleEffectiveModel
    from gpustack.validation.scheduler import EngineCompatibilityError

    prefill = RoleEffectiveModel(
        name="bound",
        source="local_path",
        local_path="/model",
        owner_principal_id=1,
        backend=BackendEnum.SGLANG,
        backend_version="1.0.0",
        disaggregation={"mode": "sglang-mooncake"},
        run_command=command,
        env={"CP": "2"},
        backend_parameters=parameters,
    )
    prefill._frozen_pd_entrypoints = {
        "prefill": ["sglang", "serve", "--attn-dp-size=2"]
    }
    view, stages, errors = await scheduler._sglang_selector_model(
        AsyncMock(), prefill, BackendEnum.SGLANG, "prefill"
    )
    assert view and not errors
    catalog.assert_not_awaited()
    assert prefill.backend_parameters == parameters
    if not reason:
        assert find_last_int_parameter(view.backend_parameters, ["attn-dp-size"]) == 2
        assert find_last_int_parameter(view.backend_parameters, ["tp-size"]) == 8
        assert find_last_int_parameter(view.backend_parameters, ["pp-size"]) == 2
        return
    selector = scheduler.build_candidate_selector(
        config, view, [], resource_view=ResourceView([]), sglang_local_tp_stages=stages
    )
    with pytest.raises(EngineCompatibilityError, match=reason):
        selector._validate_and_set_arguments()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters, expected", [([], 0.62), (["--mem_fraction_static=0.7"], 0.7)]
)
async def test_local_tp_and_memory_share_one_version_lookup(
    config, monkeypatch, catalog, parameters, expected
):
    version = catalog.return_value[0].version_configs.root[VERSION]
    version.run_command = COMMAND + " --mem-fraction-static=0.62"
    candidate, messages, _ = await _select(
        config, monkeypatch, [2, 2], backend_version="", backend_parameters=parameters
    )
    assert candidate, messages
    catalog.assert_awaited_once()
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}
    assert candidate.computed_resource_claim.vram_utilization == expected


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
    "command,parameters,attention",
    [
        (COMMAND + " --dp=2", ["--dp-size=1"], {}),
        (COMMAND + " --dp-size=2 --enable-dp-attention", [], {}),
        (COMMAND, ["--dp-size=2", "--enable-dp-attention"], {}),
        (COMMAND + " --attn-dp-size=2", [], {"attention_dp": 2}),
        (COMMAND, ["--attn-dp-size=2"], {"attention_dp": 2}),
        (COMMAND + " --name 'text --dp-size=2'", [], {}),
    ],
)
async def test_local_tp_pipeline_keeps_shared_weights(
    config, monkeypatch, catalog, command, parameters, attention
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2, 2],
        run_command=command,
        backend_parameters=parameters,
    )
    assert candidate, messages
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1, **attention}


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
    "command,parameters",
    [
        (None, ["--tp=2", "--pp-size=2"]),
        ("--model-path {{model_path}} --tp=2 --pp-size=2", []),
        ("--tp=4 --pp-size=1 --nnodes=1", ["--tp=2", "--pp-size=2", "--nnodes=2"]),
        (COMMAND, []),
    ],
)
async def test_manual_pipeline_uses_two_of_three_pins_per_worker(
    config, monkeypatch, catalog, command, parameters
):
    pool = _stage_pool([3, 3], 4)
    original = pool.model_copy(deep=True)
    candidate, messages, model = await _select(
        config,
        monkeypatch,
        [3, 3],
        gpu_gib=52,
        gpu_selector=pool,
        backend_version="1.0.0",
        run_command=command,
        backend_parameters=[*parameters, "--mem-fraction-static=0.5"],
    )
    assert candidate, messages
    assert model.gpu_selector == original
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}
    [follower] = candidate.subordinate_workers
    for member in (candidate, follower):
        assert len(member.gpu_indexes) == 2
        assert member.computed_resource_claim.vram == {
            index: 26 << 30 for index in member.gpu_indexes
        }
    assert not candidate.overcommit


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
@pytest.mark.parametrize("versioned", [False, True])
@pytest.mark.parametrize(
    "widths,stages,per_replica,enabled,hint",
    [
        ([2, 2], 2, 2, False, "distributed_inference_across_workers"),
        ([2, 2, 2], 3, 3, False, "distributed_inference_across_workers"),
        ([2, 2], 3, 3, False, "Pin GPUs on 3 different workers"),
        ([2, 2], 2, 3, False, "gpus_per_replica"),
        ([2], 2, 2, False, "Pin GPUs on 2 different workers"),
        ([2], 2, 2, True, "Pin GPUs on 2 different workers"),
        ([2, 2], 2, 4, False, None),
        ([2, 2], 2, 2, True, None),
        ([2, 2], 2, 2, None, None),
    ],
)
async def test_manual_stage_pool_distributed_guidance(
    config, monkeypatch, catalog, versioned, widths, stages, per_replica, enabled, hint
):
    command = COMMAND.replace("size=2", f"size={stages}")
    if versioned:
        catalog.return_value[0].version_configs.root[VERSION].run_command = command
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        widths,
        distributed=enabled,
        gpu_selector=_stage_pool(widths, per_replica),
        run_command=None if versioned else command,
        backend_version=VERSION if versioned else None,
    )
    if hint is None:
        assert candidate, messages
        members = [candidate, *candidate.subordinate_workers]
        assert [len(w.gpu_indexes) for w in members] == [per_replica // stages] * stages
        return
    assert candidate is None
    message = " ".join(messages)
    assert hint in message
    if hint != "distributed_inference_across_workers":
        assert "distributed_inference_across_workers" not in message
    if hint != "gpus_per_replica":
        assert "gpus_per_replica" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, None])
async def test_manual_stage_pool_missing_worker_guidance(
    config, monkeypatch, catalog, enabled
):
    candidate, messages, _ = await _select(
        config,
        monkeypatch,
        [2],
        distributed=enabled,
        gpu_selector=_stage_pool([2, 2], 2),
        run_command=COMMAND,
    )
    assert candidate is None
    message = " ".join(messages)
    assert "Check that the pinned GPUs are available" in message
    assert "gpus_per_replica" not in message
    assert "distributed_inference_across_workers" not in message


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


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["entrypoint", "version_command", "model_command"])
@pytest.mark.parametrize("policy", [None, "--policy", "--dp-rank-policy"])
@pytest.mark.parametrize("attention", [False, True])
@pytest.mark.parametrize("widths", [[2], [1, 1]])
async def test_command_ranks_plan_and_launch_smg(
    config, monkeypatch, catalog, source, policy, attention, widths
):
    from gpustack.api.exceptions import BadRequestException
    from gpustack.routes import models
    from gpustack.routes.model_instances import _validate_sglang_component_layout
    from gpustack.schemas.models import (
        ModelInstance,
        ROUTER_DEFAULT_MEMORY,
        SourceEnum,
    )
    from gpustack.utils import network
    from gpustack.worker.serve_manager import ServeManager
    from tests.server.test_sync_replicas_roles import _run as sync_replicas
    from tests.worker.backends.test_backend import _sglang_launch_backend

    definition = catalog.return_value[0]
    version = definition.version_configs.root[VERSION]
    version.image_name = "gpustack/runner:cuda13.0-sglang1.0.0"
    option = "--attn-dp-size=2 --tp=2" if attention else "--dp-size=2"
    version.entrypoint = "sglang serve" + (
        " " + option if source == "entrypoint" else ""
    )
    version.run_command = "--model-path {{model_path}}"
    if source == "version_command":
        version.run_command += " " + option
    command = (
        "--model-path {{model_path}} " + option if source == "model_command" else None
    )
    parameters = [f"{policy}=round_robin"] if policy else []
    candidate, messages, model = await _select(
        config,
        monkeypatch,
        widths,
        backend_version=VERSION,
        run_command=command,
        backend_parameters=parameters,
    )
    if len(widths) == 2 and not attention:
        assert candidate is None
        assert SGLANG_MULTI_NODE_DP_ERROR in " ".join(messages)
        return
    assert candidate, messages
    assert candidate.computed_resource_claim.ram == ROUTER_DEFAULT_MEMORY
    assert len(candidate.planned_ports) == (16 if attention else 3)
    model.id, model.source = 1, SourceEnum.HUGGING_FACE
    session = AsyncMock()
    await models.validate_model_in(session, model, backend_families={})
    valid, errors = await evaluator.evaluate_model_input(
        session, model, backend_families={}
    )
    assert valid, errors

    [replica] = (await sync_replicas(model, [])).created
    mi = ModelInstance.model_validate(replica, update={"id": 1})
    assert mi.distributed_servers.workloads == []
    await scheduler.apply_candidate_to_instance(
        session,
        model,
        mi,
        candidate,
        backend_families={},
        commit=False,
        admission={1: mi},
    )
    assert ServeManager._managed_launcher_available(mi, model)
    monkeypatch.setattr(network, "is_port_available", lambda *args, **kwargs: True)
    ServeManager._select_sglang_ports(mi, model, set(), "40000-40063")
    assert mi.named_ports["_sglang_connecting"].count == (14 if attention else 1)
    assert "_sglang_smg_metrics" not in mi.named_ports
    assert not model.image_name and model.backend_parameters == parameters

    for member in [mi, *(mi.distributed_servers.subordinate_workers or [])]:
        backend = _sglang_launch_backend(config, monkeypatch)
        backend._model = backend._model_spec = model
        backend._model_instance = mi
        backend.inference_backend = definition
        backend._worker = SimpleNamespace(id=member.worker_id, ip=member.worker_ip)
        backend._start()
        manifests, plans = backend._workload_plan_callback.call_args.args
        _validate_sglang_component_layout(mi, model, manifests)
        engine = manifests[0].component
        assert engine.router_version == "0.1.0"
        if member is mi:
            assert engine.dp_size == 2
            router = plans[1].containers[0].execution
            assert router.command == ["sgl-router"]
            assert ("round_robin" if policy else "least_in_flight") in router.args
            engine.dp_size = 1
            with pytest.raises(BadRequestException) as error:
                _validate_sglang_component_layout(mi, model, manifests)
            assert "DP size differs" in error.value.message
        else:
            assert engine.dp_size is None and len(plans) == 1


@pytest.mark.asyncio
async def test_sglang_placement_respects_instance_routing_generation(catalog):
    from gpustack.schemas.models import DistributedServers
    from gpustack.utils.sglang_port_layout import sglang_port_layout
    from tests.utils.model import new_model, new_model_instance

    model = new_model(
        1,
        "sg",
        huggingface_repo_id="test/model",
        backend="SGLang",
        backend_version=VERSION,
    )
    version = catalog.return_value[0].version_configs.root[VERSION]
    version.image_name = "gpustack/runner:cuda13.0-sglang1.0.0"
    version.run_command = "--dp-size=2"
    instance = new_model_instance(1, "engine", 1)
    session = AsyncMock()

    async def placement():
        return await scheduler._placement_models(
            session, model, BackendEnum.SGLANG, None, instance
        )

    # Existing Engine-only instances must not be charged for a new Router.
    launch, _, _, errors = await placement()
    assert not errors and not sglang_port_layout(launch, None, [2]).components

    replica = await evaluator.ordinary_replica_launch(session, model, cached=True)
    instance.distributed_servers = DistributedServers(
        workloads=[], sglang_routing_plan=replica.plan
    )
    launch, _, _, errors = await placement()
    layout = sglang_port_layout(launch, None, [2])
    assert not errors and layout.components and layout.ranks == 2
    version.run_command = "--dp-size=4"
    _, selector, _, errors = await placement()
    assert selector is None and "Restart Model" in errors[0]
    with pytest.raises(ValueError, match="4 routing ranks"):
        layout.validate_runtime_port_demand(instance, ["--dp=4"])
    with pytest.raises(ValueError, match="attention DP"):
        layout.validate_runtime_port_demand(instance, ["--attn-dp-size=2"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "widths",
    [[3, 3], [3, 2], [3, 3, 3], [3, 3, 2]],
    ids=["3+3", "3+2", "3+3+3", "3+3+2"],
)
async def test_manual_fixed_tp_in_run_command_selects_equal_subset(
    config, monkeypatch, catalog, widths
):
    workers = [
        linux_nvidia_4_4080_16gx4(),
        linux_nvidia_4_4080_16gx4(),
        linux_nvidia_4_4080_16gx4(),
    ][: len(widths)]
    for idx, (worker, width) in enumerate(zip(workers, widths), start=1):
        worker.id = idx
        worker.name = chr(ord("a") + idx - 1)
        worker.system_principal_id = idx
        worker.status.gpu_devices = worker.status.gpu_devices[:width]
        for gpu in worker.status.gpu_devices:
            gpu.memory.total = 52 << 30
    ids = [
        f"{worker.name}:cuda:{gpu.index}"
        for worker in workers
        for gpu in worker.status.gpu_devices
    ]
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(side_effect=lambda candidates: (candidates, [])),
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
    model = Model(
        name="fixed-tp-subset",
        source="huggingface",
        huggingface_repo_id="test/model",
        categories=["llm"],
        backend=BackendEnum.SGLANG,
        distributed_inference_across_workers=True,
        run_command="--model-path {{model_path}} --tp=2 --pp-size=2",
        backend_parameters=["--mem-fraction-static=0.5"],
        gpu_selector=GPUSelector(gpu_ids=ids, gpus_per_replica=4),
        env={
            "GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30),
            "GPUSTACK_MODEL_RAM_CLAIM": str(1 << 30),
        },
    )
    session = AsyncMock()
    session.in_transaction = lambda: False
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
    assert candidate, messages
    members = [candidate, *(candidate.subordinate_workers or [])]
    assert len(members) == 2
    assert [len(m.gpu_indexes) for m in members] == [2, 2]
    assert candidate.parallelism == {"tp": 2, "pp": 2, "dp": 1}
    assert not candidate.overcommit
