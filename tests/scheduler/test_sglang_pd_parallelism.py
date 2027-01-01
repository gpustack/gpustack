"""Check PD replica sizing against the argv each SGLang Worker launches."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from gpustack.api.exceptions import BadRequestException
from gpustack.policies.resource_view import ResourceView
from gpustack.routes import models
from gpustack.scheduler import evaluator, group_schedule, port_budget, scheduler
from gpustack.scheduler.group_capacity import GroupCapacity, _RoleProjection
from gpustack.schemas.inference_backend import InferenceBackend, VersionConfigDict
from gpustack.schemas.model_revisions import PDExecutionConfig
from gpustack.schemas.models import (
    BackendEnum,
    DisaggregationSpec,
    DistributedServers,
    GPUSelector,
    ModelCreate,
    ModelPublic,
    PortBand,
    role_effective_model,
)
from gpustack.schemas.port_reservations import WorkerPortAvailability
from gpustack.server.pd.mode_catalog import get_pd_mode
from gpustack.utils.command import SGLangPDLaunch, find_last_int_parameter
from gpustack.validation.scheduler import EngineValidation
from gpustack.worker.pd_execution import project_pd_execution_model
from tests.scheduler.test_pd_group_placement import (
    _fleet,
    _members,
    _pd_model,
    _read_only_session,
)
from tests.worker.backends.test_backend import _sglang_command_contract_backend


@pytest.fixture
def deployment(monkeypatch):
    model = _pd_model(router=0)
    model.backend = BackendEnum.SGLANG.value
    model.backend_version = "1.0.0"
    model.owner_principal_id = 17
    model.categories = ["llm"]
    model.disaggregation = DisaggregationSpec(mode="sglang-mooncake")
    model.env = {"GPUSTACK_MODEL_VRAM_CLAIM": str(2 << 30), "WIDTH": "2"}
    definition = InferenceBackend(
        backend_name=model.backend,
        is_built_in=True,
        default_version=model.backend_version,
        version_configs=VersionConfigDict(root={model.backend_version: {}}),
    )
    lookup = AsyncMock(return_value=definition)
    monkeypatch.setattr(evaluator, "load_backend_definition", lookup)
    workers = _fleet("H100x8", 1)

    async def snapshots(fleet, *args, **kwargs):
        return {
            worker.id: WorkerPortAvailability(
                worker_id=worker.id, generation=uuid4(), port_range="40000-40063"
            )
            for worker in fleet
        }

    monkeypatch.setattr(group_schedule, "worker_port_snapshots", snapshots)
    monkeypatch.setattr(port_budget, "worker_port_snapshots", snapshots)
    monkeypatch.setattr(
        group_schedule, "ready_worker_ids", AsyncMock(return_value=set())
    )
    monkeypatch.setattr(
        group_schedule, "cache_instances_in", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        group_schedule.Cluster, "one_by_id", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        port_budget.CacheServiceInstance, "all_by_fields", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        scheduler.BackendFrameworkFilter,
        "filter",
        AsyncMock(side_effect=lambda fleet: (fleet, [])),
    )
    monkeypatch.setattr(
        "gpustack.policies.candidate_selectors.base_candidate_selector."
        "get_pretrained_config_with_workers",
        AsyncMock(return_value=SimpleNamespace(num_attention_heads=8)),
    )
    monkeypatch.setattr("gpustack.envs.SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE", 0)
    monkeypatch.setattr(
        "gpustack.validation.pd.runtime.cluster_vendors", AsyncMock(return_value=set())
    )
    return model, workers, lookup


async def _placements(config, model, workers, *, refused=False):
    session = _read_only_session()
    rows = _members(model)
    placed, messages = await group_schedule.schedule_group(
        session, config, model, workers, [], rows, backend_families={}
    )
    preview = await evaluator.evaluate_group(
        config,
        session,
        model,
        workers,
        [],
        model.cluster_id,
        cache_instances=[],
        backend_families={},
        check_ports=True,
    )
    role = "prefill"
    single, notes = await scheduler.find_candidate(
        session,
        config,
        model,
        workers,
        [],
        role=role,
        resource_view=ResourceView([]),
        backend_families={},
        families_by_owner={},
    )
    if refused:
        assert not placed and not preview.total and not single
        return [" ".join(items) for items in (messages, preview.messages, notes)]
    assert placed, messages
    assert preview.total, preview.messages
    assert single, notes
    for row in rows:
        candidate = placed[row.id]
        (evaluated,) = preview.candidates_by_role[row.role]
        assert candidate.gpu_indexes == evaluated.gpu_indexes
        assert candidate.parallelism == evaluated.parallelism
        assert candidate.validation_warnings == evaluated.validation_warnings
        if row.role == role:
            assert len(candidate.gpu_indexes) == len(single.gpu_indexes)
            assert candidate.parallelism == single.parallelism
            assert candidate.validation_warnings == single.validation_warnings
    return {row.role: placed[row.id] for row in rows}


def _worker(model, role, definition, gpu_indexes):
    backend = _sglang_command_contract_backend(None)
    backend._model_spec = model
    backend._model = role_effective_model(model, role)
    backend.inference_backend = definition
    mi = backend._model_instance
    mi.role = role
    mi.gpu_indexes = gpu_indexes
    mi.distributed_servers = None
    mi.named_ports = None
    backend._get_selected_gpu_devices = lambda: [
        SimpleNamespace(index=i, vendor="NVIDIA") for i in mi.gpu_indexes
    ]
    backend._pd_injection = lambda **kwargs: None
    backend._pd_template_variables = dict
    return backend


def _worker_argv(model, role, definition, candidate):
    backend = _worker(model, role, definition, candidate.gpu_indexes)
    entry = backend._get_configured_entrypoint(["sglang", "serve"])
    args, _ = backend._build_command_args(40000, False, True, entry)
    return [*entry, *args]


@pytest.mark.asyncio
@pytest.mark.parametrize("dimension", ["tp", "pp-size", "dp-size"])
@pytest.mark.parametrize(
    "source", ["entrypoint", "version", "model", "role", "parameters"]
)
async def test_pd_parallelism_across_launch_sources(
    config, deployment, dimension, source
):
    model, workers, lookup = deployment
    version = lookup.return_value.version_configs.root[model.backend_version]
    option = f"--{dimension}"
    version.entrypoint = (
        f"sglang serve {option}=2" if source == "entrypoint" else "sglang serve"
    )
    if source != "entrypoint":
        version.run_command = option + "={{WIDTH}}" if source == "version" else "--tp=8"
    if source in ("model", "role", "parameters"):
        model.run_command = option + "={{WIDTH}}" if source == "model" else "--tp=8"
    prefill, decode = model.roles
    if source == "role":
        prefill.run_command = option + "={{WIDTH}}"
    if source == "parameters":
        prefill.run_command = option + "=4"
        prefill.backend_parameters = [option + "=2"]
    decode.run_command = "--tp=4"
    if source == "entrypoint" and dimension != "tp":
        decode.backend_parameters = [option + "=1"]
    original = model.model_dump()
    candidates = await _placements(config, model, workers)
    lookup.assert_awaited()
    assert all(call.args[2] == 17 for call in lookup.await_args_list)
    for role, width in (("prefill", 2), ("decode", 4)):
        candidate = candidates[role]
        assert len(candidate.gpu_indexes) == width
        argv = _worker_argv(model, role, lookup.return_value, candidate)
        for name in ("tp", "pp", "dp"):
            size = find_last_int_parameter(argv, [name, name + "-size"], tokenized=True)
            assert (size or 1) == candidate.parallelism[name]
    assert model.model_dump() == original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dimension,pool,per_replica,accepted",
    [
        ("tp", 1, None, False),
        ("pp-size", 1, None, False),
        ("pp-size", 2, None, True),
        ("dp-size", 2, None, True),
        ("tp", 4, None, True),
        ("tp", 4, 4, False),
    ],
)
async def test_pd_manual_selection(
    config, deployment, dimension, pool, per_replica, accepted
):
    model, workers, lookup = deployment
    prefill, decode = model.roles
    prefill.run_command = f"--{dimension}=2"
    prefill.gpu_selector = GPUSelector(
        gpu_ids=[f"{workers[0].name}:cuda:{i}" for i in range(pool)],
        gpus_per_replica=per_replica,
    )
    decode.run_command = "--dp-size=2"
    decode.gpu_selector = GPUSelector(
        gpu_ids=[f"{workers[0].name}:cuda:{i}" for i in (6, 7)]
    )
    result = await _placements(config, model, workers, refused=not accepted)
    if accepted:
        for role, candidate in result.items():
            assert len(candidate.gpu_indexes) == 2
            argv = _worker_argv(model, role, lookup.return_value, candidate)
            assert "--tp-size" not in argv
    assert prefill.gpu_selector.gpus_per_replica == per_replica


@pytest.mark.asyncio
@pytest.mark.parametrize("claim_gib,slots", [(256, 0), (2, 1)])
async def test_pd_capacity_notes_do_not_count_one_worker_as_the_fleet(
    config, deployment, claim_gib, slots
):
    model, _, _ = deployment
    workers = _fleet("A100x2", 2, cards=1)
    model.distributed_inference_across_workers = True
    model.env["GPUSTACK_MODEL_VRAM_CLAIM"] = str(claim_gib << 30)
    prefill = model.roles[0]
    prefill.replicas = 2
    prefill.backend_parameters = ["--tp=1", "--pp-size=2"]
    capacity = GroupCapacity(config, model, workers, [], resource_view=ResourceView([]))

    counts = await capacity("prefill", [w.id for w in workers], [])
    notes = " ".join(capacity.notes_for("prefill"))
    assert sum(counts.values()) == slots, notes
    assert "VRAM" in notes
    assert "requires 2 GPUs per replica" not in notes


@pytest.mark.asyncio
async def test_pd_unavailable_catalog_refuses_placement(config, deployment):
    model, workers, lookup = deployment
    lookup.side_effect = RuntimeError("private details")
    errors = await _placements(config, model, workers, refused=True)
    for message in errors:
        assert "SGLang backend launch configuration" in message
        assert "private details" not in message


@pytest.mark.parametrize(
    "argv,env,distinct",
    [
        (["--tp=4"], {"A": "1", "B": "2"}, True),
        (["--tp=2"], {"A": "1", "B": "3"}, True),
        (["--tp=2"], {"B": "2", "A": "1"}, False),
    ],
)
def test_pd_offer_cache_distinguishes_launch_inputs(
    config, deployment, argv, env, distinct
):
    model, workers, _ = deployment
    capacity = GroupCapacity(config, model, workers, [], resource_view=ResourceView([]))
    for role, launch in (
        ("prefill", SGLangPDLaunch(["--tp=2"], {"A": "1", "B": "2"})),
        ("decode", SGLangPDLaunch(argv, env)),
    ):
        effective = role_effective_model(model, role)
        effective._sglang_pd_launch = launch
        capacity._projected[role] = _RoleProjection(effective, False)
    keys = {capacity._projection_cache_key(role) for role in ("prefill", "decode")}
    assert len(keys) == (2 if distinct else 1)


def _bind(model, entry, command):
    """Load a saved revision whose role settings are independent of the live model."""
    mode = get_pd_mode(model.disaggregation.mode.value)
    execution = PDExecutionConfig(
        revision=1,
        spec=ModelCreate.model_validate(model).model_dump(),
        plan={
            "mode": mode.name,
            "mode_spec": mode,
            "topology": "pd",
            "router": "sgl-router",
            "catalog_digest": "test",
            "roles": {
                role.name: {
                    "backend": "SGLang",
                    "backend_version": role.backend_version or model.backend_version,
                    "image_name": "example/runner",
                    "image_source": "runner",
                    "command_source": "backend_version",
                    "entrypoint": entry if role.name == "prefill" else None,
                    "run_command": (
                        command if role.name == "prefill" else role.run_command
                    ),
                    "env": model.env,
                    "backend_parameters": role.backend_parameters or [],
                    "ports": mode.role(role.name).ports,
                }
                for role in model.roles
            },
        },
    )
    live = ModelPublic.model_validate(
        model, update={"created_at": "2026-01-01", "updated_at": "2026-01-01"}
    )
    return project_pd_execution_model(live, execution), execution.plan


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [False, True])
async def test_pd_unresolved_flags_defer_attention_cp_until_launch(
    config, deployment, bound
):
    model, workers, lookup = deployment
    command = "{{EXTRA_FLAGS}} --tp=2 --attn-cp-size=4"
    draft = ModelCreate.model_validate(model)
    plan = None
    if bound:
        model, plan = _bind(model, ["sglang", "serve"], command)
    else:
        lookup.return_value.version_configs.root[model.backend_version].run_command = (
            command
        )
    await models.validate_model_in(
        _read_only_session(),
        draft,
        backend_families={},
        owner_principal_id=17,
        plan_verified=bound,
        pd_plan=plan,
    )
    candidates = await _placements(config, model, workers)
    assert candidates["prefill"].parallelism["tp"] == 2
    if bound:
        lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_pd_bound_revision_never_uses_live_command(config, deployment):
    model, workers, lookup = deployment
    model.run_command = "--tp=8"
    model.roles[1].run_command = "--dp-size=2"
    bound, _ = _bind(model, ["sglang", "serve", "--pp-size=4"], "--pp-size={{WIDTH}}")
    lookup.side_effect = AssertionError("bound roles must not query the catalog")
    candidates = await _placements(config, bound, workers)
    for role, dimension in (("prefill", "pp"), ("decode", "dp")):
        candidate = candidates[role]
        assert len(candidate.gpu_indexes) == candidate.parallelism[dimension] == 2
        argv = _worker_argv(bound, role, Mock(spec=[]), candidate)
        assert find_last_int_parameter(argv, [dimension + "-size"], tokenized=True) == 2
        assert not any(arg.startswith("--tp") for arg in argv)
    lookup.assert_not_awaited()


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize(
    "version,entry,command,parameters,reason",
    [
        ("1.0.0", "--enable-dp-attention", "--dp=1", ["--dp=1"], "no longer accepts"),
        ("1.0.0", "", "--enable-dp-attention", [], "no longer accepts"),
        ("0.5.21", "", "--attention-data-parallel-size 2", [], "0.5.22"),
        ("0.5.21", "--attn-dp-size=2", None, [], "0.5.22"),
        ("1.0.0", "--dp=2", "--attn-dp-size=2", [], "cannot combine"),
        ("1.0.0", "--nnodes=2", "--dp=2", [], "multi-node"),
        ("1.0.0", "--attn-dp-size=2", "--tp=1", [], "must be divisible"),
        (
            "1.0.0",
            "--tp=2",
            "--attn-dp-size={{WIDTH}} --attn-cp-size=2",
            [],
            "must be divisible",
        ),
    ],
)
@pytest.mark.asyncio
async def test_pd_validation_across_admission_placement_and_worker(
    config, deployment, caplog, bound, version, entry, command, parameters, reason
):
    model, workers, lookup = deployment
    prefill, decode = model.roles
    prefill.backend_version = version
    prefill.backend_parameters = parameters
    decode.backend_version = "0.5.23"
    definition = lookup.return_value
    entrypoint = "sglang serve " + entry
    definition.version_configs = VersionConfigDict(
        root={version: {"entrypoint": entrypoint, "run_command": command}}
    )
    plan = None
    if bound:
        execution, plan = _bind(model, entrypoint.split(), command)
        lookup.side_effect = AssertionError("bound roles must not query the catalog")
        definition = Mock(spec=[])
    else:
        execution = model
    draft = ModelCreate.model_validate(model).model_copy(deep=True)
    options = dict(
        backend_families={}, owner_principal_id=17, plan_verified=bound, pd_plan=plan
    )
    with pytest.raises(BadRequestException) as error:
        await models.validate_model_in(_read_only_session(), draft, **options)
    assert reason in error.value.message
    if not bound:
        assert all(call.args[2] == 17 for call in lookup.await_args_list)
    draft.roles[0].scheduler_validation = "warn"
    warnings = []
    await models.validate_model_in(
        _read_only_session(), draft, validation_warnings=warnings, **options
    )
    assert (
        len(warnings) == 1
        and warnings[0].startswith("prefill: ")
        and reason in warnings[0]
    )

    errors = await _placements(config, execution, workers, refused=True)
    for message in errors:
        assert reason in message
    backend = _worker(execution, "prefill", definition, [0, 1])
    mi = backend._model_instance
    if "nnodes" not in entry:
        mi.named_ports = {"_sglang_connecting": PortBand(base=40001, count=14)}
    backend._get_configured_image = lambda: "example/runner"
    backend._get_configured_env = lambda **kwargs: {}
    backend._get_serving_command_script = lambda env: None
    backend._record_injected_parameters = Mock()
    backend._create_workload = Mock()
    with pytest.raises(ValueError, match=reason):
        backend._start()
    backend._create_workload.assert_not_called()
    mi.scheduler_validation_result = EngineValidation(mode="warn")
    backend._start()
    assert reason in caplog.text
    backend._create_workload.assert_called_once()
    if bound:
        lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("pp", [1, 2])
async def test_pd_local_tp_uses_pipeline_workers(config, deployment, bound, pp):
    model, workers, lookup = deployment
    workers[:] = _fleet("A100x2", 3)
    prefill, decode = model.roles
    prefill.gpu_selector = GPUSelector(
        gpu_ids=[f"{worker.name}:cuda:{i}" for worker in workers[:2] for i in range(2)]
    )
    decode.gpu_selector = GPUSelector(gpu_ids=[f"{workers[-1].name}:cuda:0"])
    decode.run_command = "--tp=1"
    command = "--tp={{gpu_count}} --pp-size=" + str(pp)
    definition = lookup.return_value
    if bound:
        model, _ = _bind(model, ["sglang", "serve"], command)
        definition = Mock(spec=[])
    else:
        definition.version_configs.root[model.backend_version].run_command = command

    placed = await _placements(config, model, workers)
    candidate = placed["prefill"]
    assert candidate.parallelism["tp"] == candidate.parallelism["pp"] == 2
    (other,) = candidate.subordinate_workers
    assert len(candidate.gpu_indexes) == len(other.gpu_indexes) == 2
    backend = _worker(model, "prefill", definition, candidate.gpu_indexes)
    mi = backend._model_instance
    mi.distributed_servers = DistributedServers(subordinate_workers=[other])
    mi.named_ports = {"_sglang_connecting": PortBand(base=40001)}
    argv, _ = backend._build_command_args(40000, True, True, ["sglang", "serve"])
    assert find_last_int_parameter(argv, ["tp", "tp-size"], tokenized=True) == 2
    assert find_last_int_parameter(argv, ["pp-size"], tokenized=True) == 2
    if bound:
        lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["--tp={{gpu_count}} --dp=2", "--tp=2 --dp=2"])
async def test_pd_cannot_spread_independent_dp_across_workers(
    config, deployment, command
):
    model, workers, _ = deployment
    workers[:] = _fleet("A100x2", 3)
    model.roles[0].run_command = command
    errors = await _placements(config, model, workers, refused=True)
    for message in errors:
        assert "independent" in message or "multi-node" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [False, True])
async def test_pd_warn_reports_removed_flag_in_preview_and_placement(
    config, deployment, bound
):
    model, workers, lookup = deployment
    model.roles[0].scheduler_validation = "warn"
    model.roles[1].backend_version = "0.5.23"
    entry = ["sglang", "serve", "--enable-dp-attention"]
    if bound:
        model, _ = _bind(model, entry, "--tp=2")
    else:
        version = lookup.return_value.version_configs.root[model.backend_version]
        version.entrypoint = " ".join(entry)
        version.run_command = "--tp=2"
    placed = await _placements(config, model, workers)
    (warning,) = placed["prefill"].validation_warnings
    assert "no longer accepts" in warning
    assert not placed["decode"].validation_warnings
    if bound:
        lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_pd_empty_version_uses_default_command_and_prices_ports(
    config, deployment, monkeypatch
):
    model, workers, lookup = deployment
    version = lookup.return_value.version_configs.root[model.backend_version]
    version.image_name = "example/runner"
    version.run_command = "--tp=2 --attn-dp-size=2"
    model.backend_version = ""
    model.roles[1].run_command = "--tp=1"
    candidates = await _placements(config, model, workers)
    assert len(candidates["prefill"].gpu_indexes) == 2
    assert model.backend_version == ""
    worker = workers[0]
    snapshots = AsyncMock(
        return_value={
            worker.id: WorkerPortAvailability(
                worker_id=worker.id, generation=uuid4(), port_range="40000-40012"
            )
        }
    )
    monkeypatch.setattr(group_schedule, "worker_port_snapshots", snapshots)
    monkeypatch.setattr(port_budget, "worker_port_snapshots", snapshots)
    messages = await _placements(config, model, workers, refused=True)
    assert all("port" in message for message in messages)
